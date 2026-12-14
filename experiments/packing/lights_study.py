"""Execute or independently replay frozen event-space plans on the official 4x6 puzzle."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from . import lights, trial
from . import lights_fit as fit
from . import protocol as p

LOCK = Path("benchmarks/packing/lights.json")
ROOT = fit.ROOT / "official"


def design():
    fit.verify()
    return dict(
        related=trial.verify(),
        arms=list(lights.ARMS),
        groups=list(p.GROUPS),
        tasks=5,
        per_group=10,
        budget=lights.CAP,
        source=fit.PIN,
        weights=p.digest(fit.FIT),
        training=p.digest(fit.FIT.with_suffix(".json")),
        code={
            f: p.digest(f)
            for f in (
                "experiments/packing/lights.py",
                "experiments/packing/lights_fit.py",
                "experiments/packing/lights_study.py",
                "fiberjepa/reflections.py",
            )
        },
        reset="evaluation",
    )


def verify():
    p.check(design() == json.loads(LOCK.read_text()), "Different episode plan")
    return p.digest(LOCK)


def paths(method, group, t):
    name = ROOT / method / f"{group}_{t}"
    return name.with_suffix(".npz"), name.with_suffix(".json"), name.with_suffix(".replay")


def pack(rows):
    return {
        k: (np.concatenate if k in ("actions", "choices", "history", "when") else np.stack)(
            [r[k] for r in rows]
        )
        for k in rows[0]
    }


def validate(d, args):
    m, g, t = args
    total = int(d["length"].sum())
    count = int(d["count"].sum())
    p.check(
        m in lights.ARMS and d["seed"].tolist() == [p.seed_for(g, t, i) for i in range(10)],
        "Bad seed stream",
    )
    p.check(
        d["actions"].shape == (total, 5)
        and d["actions"].dtype == np.float32
        and abs(d["actions"]).max() <= 1
        and d["choices"].shape == (total, 5),
        "Bad commands",
    )
    p.check(
        d["initial"].shape == d["end"].shape == (10, 115) and d["goal"].shape == (10, fit.SIZE),
        "Bad observations",
    )
    p.check(
        d["history"].shape == (count + 10, fit.SIZE)
        and d["when"].shape == (count,)
        and np.isin(d["history"], [0, 1]).all(),
        "Invalid event history",
    )
    p.check(
        all(np.isfinite(a).all() for a in d.values())
        and (d["length"] > 0).all()
        and (d["length"] <= lights.CAP).all()
        and (d["solved"] | (d["length"] == lights.CAP)).all(),
        "Bad duration",
    )
    p.check(
        (d["choices"] >= 0).all() and (d["choices"][:, :2] < [fit.SIZE, len(lights.STAGES)]).all(),
        "Bad decision",
    )
    a = fit.switches(d["initial"])[0]
    b = fit.switches(d["end"])[0]
    ix = 0
    for i, (n, x) in enumerate(
        zip(d["count"], trial.split_arrays(d, "when", "count"), strict=True)
    ):
        chain = d["history"][ix : ix + n + 1]
        np.testing.assert_array_equal(chain[0], a[i])
        np.testing.assert_array_equal(chain[-1], b[i])
        p.check(
            (x > 0).all()
            and (np.diff(x) > 0).all()
            and (x <= d["length"][i]).all()
            and np.any(np.diff(chain, axis=0) != 0, axis=1).all(),
            "Bad event times",
        )
        arrived = (chain == d["goal"][i]).all(1)
        p.check(
            not arrived[:-1].any()
            and (arrived[-1] == d["solved"][i])
            and (not arrived[-1] or (n and x[-1] == d["length"][i])),
            "Invalid first hit",
        )
        ix += n + 1


def read(args):
    file, receipt, _ = paths(*args)
    h = json.loads(receipt.read_text())
    p.check(
        h["file"] == p.digest(file) and h["key"] == list(args) and h["lock"] == p.digest(LOCK),
        "Invalid receipt",
    )
    with np.load(file, allow_pickle=False) as f:
        d = dict(f)
    validate(d, args)
    p.check(h["starts"] == trial.identities(d), "Bad start keys")
    return d, h


def replay_key(d, r):
    return dict(
        receipt=p.digest(r),
        actions=p.key(d["actions"]),
        history=p.key(d["history"], d["when"]),
        end=p.key(d["end"]),
        total=int(d["length"].sum()),
        solved=int(d["solved"].sum()),
    )


def worker(job):
    args, replay = job
    m, g, t = args
    if not hasattr(worker, "env"):
        worker.env = lights.make()
        worker.policies = {}
    env = worker.env
    path, receipt, audit = paths(*args)
    seeds = [p.seed_for(g, t, i) for i in range(10)]
    if receipt.exists():
        d, _ = read(args)
    else:
        p.check(not replay, "No trajectories")
        if m not in worker.policies:
            worker.policies[m] = lights.Planner(m)
        agent = worker.policies[m]
        d = pack([lights.episode(env, k, t, agent) for k in seeds])
        validate(d, args)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".writing")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **d)
        tmp.replace(path)
        h = dict(
            lock=p.digest(LOCK),
            key=list(args),
            file=p.digest(path),
            starts=trial.identities(d),
            motion=agent.act.weight_sha,
        )
        tmp.write_text(json.dumps(h, indent=2) + "\n")
        tmp.replace(receipt)
    if replay and not audit.exists():
        again = pack(
            [
                lights.episode(env, k, t, tape=a)
                for k, a in zip(seeds, trial.split_arrays(d, "actions", "length"), strict=True)
            ]
        )
        for k, v in again.items():
            np.testing.assert_array_equal(v, d[k], err_msg=k)
        tmp = audit.with_suffix(".writing")
        tmp.write_text(json.dumps(replay_key(d, receipt), indent=2) + "\n")
        tmp.replace(audit)
    return (
        *args,
        int(d["solved"].sum()),
        int(d["length"].sum()),
        int(d["misses"].sum()),
        int(d["unexpected"].sum()),
    )


if __name__ == "__main__":
    pr = argparse.ArgumentParser(description=__doc__)
    pr.add_argument("phase", choices=("lock", "run", "replay"))
    pr.add_argument("--workers", type=int, default=1)
    a = pr.parse_args()
    if a.phase == "lock":
        p.check(not ROOT.exists(), "Already evaluated")
        with LOCK.open("x") as f:
            f.write(json.dumps(design(), indent=2) + "\n")
        print(verify())
    else:
        verify()
        jobs = [
            ((m, g, t), a.phase == "replay")
            for g in p.GROUPS
            for t in range(1, 6)
            for m in lights.ARMS
        ]
        with multiprocessing.get_context("forkserver").Pool(processes=a.workers) as pool:
            for j, v in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(f"{j}/{len(jobs)}", a.phase, *v, flush=True)
