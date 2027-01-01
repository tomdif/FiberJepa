"""Do the same 32 actor paths become useful by continuing to the goal time?

This is a first-decision audit. The first 16 commands and actor conditioning
are held fixed. No panel choice depends on the observed hit or environment.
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
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recourse as method
from . import omni_v12_surrogate_control as trainer
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "comparison/length_pairs"
BLOCK = 4
SIZE = 16
START = 32


def distances(z, g, p):
    w = (z - g).float().square().mean(-1)
    w = 0.20 + 0.80 * w / w.mean().clamp_min(1.0e-5)
    return ((p - g).float().square().mean(-1) * w).mean(-1)


def replay(env, db, i, j, u):
    hits = []
    checks = []
    for k, tape in enumerate(u):
        assert not fork.execute(env, db, i, j, [])
        first = 0
        for l, a in enumerate(tape, 1):
            _, _, hit, trunc, _ = env.step(a.astype(np.float64))
            assert not trunc
            if hit:
                first = l
                break
        hits.append(first)
        if k in (0, 18, 31):
            frame = env.render().copy()
            repeat = fork.execute(env, db, i, j, tape)
            delta = np.abs(frame.astype(np.int16) - env.render())
            assert repeat == first
            checks.append(dict(index=k, hit=first, maximum=int(delta.max()), mean=float(delta.mean())))
    return hits, checks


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
    fn = method.pool

    def capture(samples, last, mask, noise):
        record["samples"] = samples
        return fn(samples, last, mask, noise)

    with patch.object(method, "score", cache), patch.object(method, "pool", capture):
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

    samples = record["samples"]
    tail = torch.cat([samples[:, 4:], samples[:1, 4:].expand(16, -1, -1, -1)], 0) * mask[0]
    assert tail.shape == (32, 4, 4, 8)
    all_ = torch.cat([record["a"], tail], 1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        more, a, b = net.world.rollout_twin(p[:, -1], p[:, -1] - p[:, -2], tail, mask.expand(32, 8))
    spread = (a - b).float().square().mean((-1, -2))
    total = torch.cat([p, more.float()], 1)
    values = {}
    for n in (6, 8):
        unc = (4 * record["u"] + spread[:, : n - 4].sum(1)) / n
        cost = method.score(z, goal, total[:, :n], unc, all_[:, :n])
        values[str(n)] = dict(cost=cost.tolist(), pick=int(cost.argmin()))
    actions = all_.flatten(1, 2)[..., : db.axes].cpu().numpy()
    out, repeats = replay(env, db, i, j, actions)
    assert [v if v <= 16 else 0 for v in out] == prev["hits"]
    return dict(
        i=i,
        j=j,
        pair=f.sha(np.concatenate([x, g])),
        old=file_digest(reference),
        prior=pick,
        actions=actions.tolist(),
        predicted=distances(z, goal, total).tolist(),
        spread=spread.tolist(),
        values=values,
        hits=out,
        checks=repeats,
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
        kinds=[4, 6, 8],
        parent=file_digest(old.ROOT / "plan.json"),
        block=BLOCK,
        size=SIZE,
        start=START,
        width=method.WIDTH,
        horizon=8,
        budget=32,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                surrogate_control=trainer,
                forecast_pairs=old,
                recourse=method,
                omni_v5=trainer.omni_v5,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        criterion="Disentangle insufficient time from bad proposals in the 32-path screen. The same 32 x 16 commands must match earlier actor draws, costs and first hits exactly or within rounding for costs. For each candidate continue the original sampled path to command 32. Extra roots retain the same first sample tail. Score at commands 16,24,32. Primary compares the 24-command winner with the 16-command winner both executed through command 24. Goal frames were recorded 25 commands away or from other episodes. Report changes in proposal coverage with extra commands. No online corrections or claim of closed-loop improvement. Wait for all groups.",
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
