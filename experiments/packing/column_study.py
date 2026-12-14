"""Replicate the tower study on fresh observations with ordered columns."""

from __future__ import annotations

import argparse
import json
import multiprocessing

import numpy as np

from . import columns, trial
from . import protocol as p
from . import support_study as prev

LOCK = prev.LOCK.with_name("columns.json")
ROOT = prev.ROOT.parent / "columns"
BLOCKS = {"native": 200, "noise": 40}
BATCH = prev.BATCH
ARMS = ("column", "fixed")
SEED = 10270391


def design():
    rng = np.random.default_rng(SEED)
    total = sum(BLOCKS.values()) * BATCH
    resets = rng.choice(2**32, size=total, replace=False)
    earlier = set(prev.design()[0]) | {
        p.seed_for(g, prev.TASK, i) for g in p.GROUPS for i in range(BATCH)
    }
    p.check(not earlier.intersection(resets), "Reused start")
    # Integer micrometres avoid a platform-dependent scaling of random draws.
    delta = np.r_[
        np.zeros(BLOCKS["native"] * BATCH, np.int64),
        rng.integers(-32000, 32001, BLOCKS["noise"] * BATCH),
    ]
    return resets, delta


def spec():
    return dict(
        base=prev.verify(),
        code=p.digest(__file__),
        policy=p.digest(columns.__file__),
        arms=list(ARMS),
        blocks=BLOCKS,
        seed=SEED,
        stream=p.key(*design()),
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Changed column study")
    return p.digest(LOCK)


def inputs(panel, block):
    i = BATCH * (block + (BLOCKS["native"] if panel == "noise" else 0))
    return [
        (int(k), int(m) / 1_000_000) for k, m in list(zip(*design(), strict=True))[i : i + BATCH]
    ]


def paths(panel, block, arm):
    name = ROOT / arm / f"{panel}_{block}"
    return name.with_suffix(".npz"), name.with_suffix(".json"), name.with_suffix(".replay")


def episode(*args, **kw):
    r = prev.episode(*args, **kw)
    q = r["reported"]
    r["changed"] = not np.array_equal(columns.scaled(q), prev.supports.scaled(q))
    return r


def read(args):
    path, receipt, _ = paths(*args)
    h = json.loads(receipt.read_text())
    p.check(
        h["file"] == p.digest(path) and h["study"] == p.digest(LOCK) and h["key"] == list(args),
        "Invalid receipt",
    )
    with np.load(path, allow_pickle=False) as v:
        d = dict(v)
    p.check(
        d["actions"].shape == (d["length"].sum(), 5)
        and d["actions"].dtype == np.float32
        and np.abs(d["actions"]).max() <= 1
        and all(np.isfinite(v).all() for v in d.values()),
        "Bad actions",
    )
    p.check(
        len(d["length"]) == BATCH
        and (d["length"] > 0).all()
        and (d["length"] <= p.CAP[prev.N]).all()
        and (d["solved"] | (d["length"] == p.CAP[prev.N])).all(),
        "Early stop",
    )
    p.check(h["starts"] == trial.identities(d), "Changed layout")
    for i, (key, off) in enumerate(inputs(*args[:2])):
        p.check(key == d["seed"][i] and off == d["offset"][i], "Wrong start")
        q = prev.perturb(d["goal"][i], off)
        np.testing.assert_array_equal(q, d["reported"][i])
        p.check(
            bool(d["changed"][i]) != np.array_equal(columns.scaled(q), prev.supports.scaled(q)),
            "Wrong flag",
        )
    return d, h


def worker(job):
    panel, block, replay = job
    if not hasattr(worker, "env"):
        worker.env = p.make(prev.N)
        worker.policies = {}
    env = worker.env
    runs = []
    summary = []
    args = inputs(panel, block)
    for arm, cls in zip(ARMS, (columns.controller(), prev.supports.controller()), strict=True):
        k = panel, block, arm
        path, receipt, audit = paths(*k)
        if receipt.exists():
            d, _ = read(k)
        else:
            p.check(not replay, "Missing trajectories")
            if arm not in worker.policies:
                worker.policies[arm] = cls(prev.N, "fiber")
            policy = worker.policies[arm]
            d = trial.pack([episode(env, s, off, policy) for s, off in args])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".writing")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **d)
            tmp.replace(path)
            r = dict(
                study=p.digest(LOCK),
                file=p.digest(path),
                key=list(k),
                starts=trial.identities(d),
                weight=policy.weight_sha,
            )
            tmp.write_text(json.dumps(r, indent=2) + "\n")
            tmp.replace(receipt)
            read(k)
        if replay and not audit.exists():
            tapes = trial.split_arrays(d, "actions", "length")
            check = trial.pack(
                [episode(env, s, off, tape=u) for (s, off), u in zip(args, tapes, strict=True)]
            )
            for field, v in check.items():
                np.testing.assert_array_equal(v, d[field])
            tmp = audit.with_suffix(".writing")
            tmp.write_text(json.dumps(prev.replay_key(d, receipt), indent=2) + "\n")
            tmp.replace(audit)
        runs.append(d)
        summary.extend([int(d["solved"].sum()), int(d["changed"].sum()), int(d["length"].sum())])
    prev.paired(*runs)
    return panel, block, *summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "run", "replay"))
    parser.add_argument("--workers", type=int, default=1)
    cfg = parser.parse_args()
    if cfg.phase == "lock":
        p.check(not ROOT.exists(), "Existing data")
        with LOCK.open("x") as f:
            f.write(json.dumps(spec(), indent=2) + "\n")
        print(verify())
    else:
        verify()
        cases = [
            (k, i, cfg.phase == "replay")
            for i in range(max(BLOCKS.values()))
            for k, n in BLOCKS.items()
            if i < n
        ]
        with multiprocessing.get_context("forkserver").Pool(processes=cfg.workers) as pool:
            for j, z in enumerate(pool.imap_unordered(worker, cases), 1):
                print(f"{j}/{len(cases)}", cfg.phase, *z, flush=True)
