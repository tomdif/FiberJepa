"""Compare paired forecasts with independent replay of every proposal.

Only the evaluator sees the environments. No outcome contributes to action
generation. Freeze candidate choices before stepping any environment.
"""

import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_continuation_eval as fork
from . import omni_v12_forecast_pairs as old
from . import omni_v12_foundation_eval as f
from . import omni_v12_inverse_span as extra
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recourse as method
from . import omni_v12_surrogate_control as trainer
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "comparison/inverse_pairs"
BLOCK = 4
SIZE = 16
START = 32


def distances(z, g, p):
    w = (z - g).float().square().mean(-1)
    w = 0.20 + 0.80 * w / w.mean().clamp_min(1.0e-5)
    return ((p - g).float().square().mean(-1) * w).mean(-1)


def collect(env, db, i, j, actions):
    snapshots = []
    hits = []
    repeats = []
    for tape in actions:
        assert not fork.execute(env, db, i, j, [])
        done = 0
        block = []
        for k, a in enumerate(tape, 1):
            _, _, hit, trunc, _ = env.step(a.astype(np.float64))
            assert not trunc
            if k % 4 == 0 or hit:
                block.append(env.render().copy())
            if hit:
                done = k
                break
        hits.append(done)
        while len(block) < 4:
            block.append(block[-1])
        snapshots.append(np.stack(block))
    for r in (0, 18, len(actions) - 1):
        hit = fork.execute(env, db, i, j, actions[r])
        assert hit == hits[r]
        x = env.render()
        delta = abs(x.astype(np.int16) - snapshots[r][-1])
        repeats.append(dict(index=r, hit=hit, maximum=int(delta.max()), mean=float(delta.mean())))
    return np.stack(snapshots), hits, repeats


@torch.inference_mode()
def trial(env, db, net, ssl, i, setting):
    j, x, g = db.select(i, setting)
    assert fork.execute(env, db, i, j, []) == 0
    runner = method.Planner(net, ssl, "open")
    original = method.score
    record = {}

    def cache(z, g, p, u, a):
        r = original(z, g, p, u, a)
        record.update(z=z, g=g, p=p, u=u, a=a, cost=r)
        return r

    torch.manual_seed(17119991 + 100 * i)
    with patch.object(method, "score", cache):
        result = runner.plan(x, g, db.axes)
    pick = runner.events[0]["pick"]
    z, goal, p = record["z"], record["g"], record["p"]
    u = record["a"].float().flatten(1, 2)[:, :, : db.axes].contiguous().cpu().numpy()
    assert np.array_equal(result[0], u[pick, :4])

    pred = distances(z, goal, p)
    assert pred.shape == (32, 4) and pick == int(record["cost"].argmin())
    reference = old.ROOT / setting / db.task / f"case_{i:03}.json"
    prev = f.read(reference)
    assert (
        u.tolist() == prev["actions"]
        and pick == prev["pick"]
        and np.allclose(prev["cost"], record["cost"].cpu().numpy(), rtol=2.0e-5, atol=1.0e-6)
    )
    mask = z.new_zeros(1, 8)
    mask[:, : db.axes] = 1.0
    banks, coeff, indices = extra.expand(z, goal, p, record["a"], record["cost"])
    bank = torch.cat(list(banks.values()))
    assert (
        torch.isfinite(bank).all() and bank.abs().max() <= 1 and not bank[:, :, :, db.axes :].count_nonzero()
    )
    values, paths, unc = extra.evaluate(net, z, goal, torch.zeros_like(z), mask, bank)
    acts = bank[:, :, :, : db.axes].flatten(1, 2).cpu().numpy()
    imgs, hits, checks = collect(env, db, i, j, acts)
    return dict(
        i=i,
        j=j,
        pair=f.sha(np.concatenate([x, g])),
        old=file_digest(reference),
        prior=pick,
        actions=acts.tolist(),
        predicted=distances(z, goal, paths).tolist(),
        unc=unc.tolist(),
        cost=values.tolist(),
        hits=hits,
        indices=indices.tolist(),
        coeff=coeff.tolist(),
        checks=checks,
        data=f.sha(imgs),
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    net, ssl = trainer.load()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plan.json"
    meta = dict(
        model=trainer.WEIGHT,
        settings=["standard", "cross"],
        tasks=f.TASKS,
        kinds=extra.KINDS,
        extra=8,
        parent=file_digest(old.ROOT / "plan.json"),
        block=BLOCK,
        size=SIZE,
        start=START,
        width=method.WIDTH,
        horizon=method.LENGTH,
        budget=16,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                surrogate_control=trainer,
                inverse_span=extra,
                forecast_pairs=old,
                recourse=method,
                omni_v5=trainer.omni_v5,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        criterion="Freeze baseline 32 first proposals before any branching. Four choices for eight more 16-command paths. Primary diagnostic is change in how many goals have any successful path when adding each arm separately, compared with the same 32 already collected. Secondary diagnostic is the pick made by unchanged scoring. Coefficients solve for goal corrections from the forecast differences at four elapsed horizons. Permute mapping back to actions as a negative control. Compare rate changes and local combination of elites. Include cases only with both sets of matched rerenders. This uses familiar development starts and fixed open-loop commands. No promotion. Wait for all reports.",
    )
    if plan.exists():
        assert f.read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    for lo in range(START, START + SIZE, BLOCK):
        for t in f.TASKS:
            guard = ROOT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                db = novel.Unseen(t)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in meta["settings"]:
                        dst = ROOT / setting / t / f"case_{i:03}.json"
                        dst.parent.mkdir(exist_ok=True, parents=True)
                        if dst.exists():
                            assert f.read(dst)["plan"] == lock
                            continue
                        r = trial(env, db, net, ssl, i, setting)
                        save_json(dst, dict(plan=lock, task=t, setting=setting, **r))
                        print(t, setting, i, round(time.monotonic() - tic, 1), flush=True)
                post = matched.probe(env, archive, "rtx")
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        before=pre,
                        after=post,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
