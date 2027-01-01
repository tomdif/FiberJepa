"""Development calibration with simulated actuator changes on all four environments.

A calibration episode contributes one four-command response. No same-state
restore for an opposing pulse. Early terminations count towards total effort.
Only the evaluator applies and grades the hidden transform.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_alignment as policy
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

BASE = f.OUT.parent / "comparison/align"
CASES = ["ordinary", "signed", "dense"]
OFFSETS = [0, 112]


def transform(d, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "ordinary":
        return np.eye(d)
    if kind == "signed":
        x = np.eye(d)[rng.permutation(d)] * rng.choice([-1.0, 1.0], d)
        if np.array_equal(x, np.eye(d)):
            x = -x
        return x
    assert kind == "dense"
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(r.diagonal())


def gather(env, db, kind, start, seed):
    d = db.axes
    B = transform(d, kind, seed)
    commands = policy.queries(d, "cpu")[:, 0, :d].numpy()
    rng = np.random.default_rng(start + 7107)
    # Complete sweeps present all directions once in randomized order.
    plan = np.concatenate([commands[rng.permutation(len(commands))] for _ in range(4)])
    n = 0
    before = []
    after = []
    rows = []
    for i in range(start, start + 104):
        f.seed(11599 + i)
        db.configure(env, i, i)
        current = env.render().copy()
        u = plan[n]
        applied = np.clip(u @ B, -1, 1)
        for j in range(4):
            _, _, hit, trunc, _ = env.step(applied.copy())
            assert not trunc
            if hit:
                break
        usable = j == 3
        row = dict(
            i=i, episode=int(db.fields["episode"][i]), block=u.tolist(), observed=usable, commands=j + 1
        )
        if usable:
            before.append(current)
            after.append(env.render().copy())
            row.update(initial=f.sha(before[-1]), following=f.sha(after[-1]))
            n += 1
        rows.append(row)
        if n == len(plan):
            break
    assert n == len(plan)
    xs, ys = [torch.from_numpy(np.stack(x)) for x in [before, after]]
    return B, rows, xs, ys, torch.from_numpy(plan)


def score(env, db, net, ssl, kind, start, seed):
    b, rows, x, y, u = gather(env, db, kind, start, seed)
    values = [policy.analyze(net, ssl, a, z, db.axes) for a, z in zip(x.split(10), y.split(10), strict=True)]
    losses, coeff, gram = [torch.cat(c).cpu() for c in zip(*values, strict=True)]
    fits = {}
    for m in [2, 4]:
        n = m * 2 * db.axes
        estimates, info = policy.fit(u[:n], losses[:n], coeff[:n])
        costs = {k: float(np.linalg.norm(e.numpy() - b) / np.sqrt(db.axes)) for k, e in estimates.items()}
        fits[str(m)] = dict(
            n=n, matrices={k: e.tolist() for k, e in estimates.items()}, estimates=info, errors=costs
        )
    return dict(
        axes=db.axes,
        environment=b.tolist(),
        observations=rows,
        effort=sum(r["commands"] for r in rows),
        loss=losses.tolist(),
        coeff=coeff.tolist(),
        gram=gram.tolist(),
        fits=fits,
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.23)
    f.seed(8435)
    net, ssl = get.load()
    plan = BASE / "plan.json"
    BASE.mkdir(exist_ok=True, parents=True)
    spec = dict(
        tasks=f.TASKS,
        model=get.WEIGHT,
        conditions=CASES,
        seeds=OFFSETS,
        control_steps=4,
        amount=0.65,
        source=file_digest(Path(__file__)),
        actor=file_digest(Path(policy.__file__)),
        loader=file_digest(Path(get.__file__)),
        guard=file_digest(Path(matched.__file__)),
        registry={t: file_digest(f.SOURCE / f"{t}.json") for t in f.TASKS},
        criterion="Ordinary must preserve exact mapping. Shifted evaluates Frobenius error per sqrt dimension, smaller is better. Guard primary. Two and four sweeps measured per context, each with both signs of every axis. Separate calibration episodes and subsequent control tasks. Development only.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for t in f.TASKS:
        dst = BASE / t
        dst.mkdir(exist_ok=True)
        receipt = dst / "guard.json"
        if receipt.exists():
            assert f.read(receipt)["plan"] == lock
            continue
        env = evaluate.make_env(t)
        try:
            archive = f.Packed(t, "joint")
            pre = matched.probe(env, archive, "rtx")
            db = f.Packed(t, "confirm")
            start = time.monotonic()
            for i in OFFSETS:
                for kind in CASES:
                    path = dst / f"{kind}_{i}.json"
                    if path.exists():
                        assert f.read(path)["plan"] == lock
                        continue
                    seed = 202656 + i
                    result = score(env, db, net, ssl, kind, i, seed)
                    save_json(path, dict(plan=lock, task=t, offset=i, kind=kind, seed=seed, **result))
                    print(
                        t,
                        i,
                        kind,
                        result["effort"],
                        [round(z, 3) for z in result["fits"]["4"]["errors"].values()],
                        flush=True,
                    )
            post = matched.probe(env, archive, "rtx")
            save_json(receipt, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - start))
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
