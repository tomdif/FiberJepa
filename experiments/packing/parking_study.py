"""Counterfactual temporary placements on a fifth, disjoint 32-cube stream."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import dense, finish, layouts, parking, precision, trial
from . import protocol as p

N = precision.N
SPLIT = "parking"
SALT = 17843951
ROOT = p.ROOT / SPLIT
LOCK = Path("benchmarks/packing/parking.json")
MODES = {
    "graph": ("fiber", "graph"),
    "rim": ("fiber", "rim"),
    "shelf": ("fiber", "shelf"),
    "affine": ("affine", "shelf"),
}


@contextmanager
def stream():
    p.check(SPLIT not in layouts.SALT and SALT not in layouts.SALT.values(), "Split collision")
    layouts.SALT[SPLIT] = SALT
    try:
        yield
    finally:
        del layouts.SALT[SPLIT]


def design():
    prev = precision.verify()

    def seeds(s):
        return [
            int(np.random.SeedSequence([layouts.SALT[s], N, j, i]).spawn(2)[1].generate_state(1)[0])
            for j in range(len(layouts.FAMILIES))
            for i in range(100)
        ]

    with precision.stream():
        old = set().union(*(seeds(s) for s in layouts.SALT))
    with stream():
        ids = seeds(SPLIT)
    p.check(len(set(ids)) == 400 and not old.intersection(ids), "Reset overlap")
    return dict(
        previous=prev,
        source=p.digest(__file__),
        planner=p.digest(parking.__file__),
        seed=SALT,
        resets=p.key(np.asarray(ids, dtype="<u4")),
        arms={k: list(v) for k, v in MODES.items()},
        cap=precision.LIMIT,
        primary=["commands", "permutation", "graph", "shelf"],
        success="precise",
    )


def verify():
    p.check(design() == json.loads(LOCK.read_text()), "Changed design")
    return p.digest(LOCK)


def policy(arm):
    from .transport import Transport

    model, mode = MODES[arm]
    if mode == "graph":
        return precision.policy("graph")
    return finish.Inspect(parking.controller(Transport, mode)(N, model), precision.LIMIT)


def paths(f, j, arm):
    stem = ROOT / arm / f"{f}_{j}"
    return tuple(stem.with_suffix(s) for s in (".npz", ".json", ".replay"))


def run_one(env, f, i, arm, ctrl):
    d = precision.episode(env, f, i, arm, ctrl, split=SPLIT)
    moves = ctrl.base.log
    # Keep continuous target coordinates for each decision, including buffers.
    d["moves"] = np.array(
        [[a["step"], a["block"], int(a["temporary"]), *a["source"], *a["dest"]] for a in moves],
        np.float64,
    )
    d["count"] = len(moves)
    return d


def check(d, f, j, arm):
    dense.check_rows(d, N, f, j, MODES[arm][0], SPLIT)
    for g, q in zip(d["goal"], d["request"], strict=True):
        np.testing.assert_array_equal(q, precision.target(g, arm))
    p.check(
        d["moves"].shape == (d["count"].sum(), 9) and (d["count"] > 0).all(), "Incomplete record"
    )
    for a, v in zip(
        trial.split_arrays(d, "moves", "count"),
        trial.split_arrays(d, "selection", "length"),
        strict=True,
    ):
        steps = a[:, 0].astype(int)
        p.check(
            steps[0] == 0
            and (np.diff(steps) > 0).all()
            and steps[-1] < len(v)
            and np.isin(a[:, 2], [0, 1]).all(),
            "Bad move",
        )
        np.testing.assert_array_equal(a[:, 1], v[steps, 1])


def read(k):
    path, receipt, _ = paths(*k)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(k)
        and meta["data"] == p.digest(path)
        and meta["design"] == p.digest(LOCK),
        "Bad stamp",
    )
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    with stream():
        check(d, *k)
    p.check(meta["starts"] == trial.identities(d), "Different layouts")
    return d, meta


def replay(env, d, k):
    f, j, arm = k
    tapes = zip(
        *(trial.split_arrays(d, v, "length") for v in ("actions", "selection")), strict=True
    )
    rows = []
    for i, (a, s) in enumerate(tapes):
        tape = [(u, *v) for u, v in zip(a, s, strict=True)]
        rows.append(precision.episode(env, f, j * dense.BATCH + i, arm, tape=tape, split=SPLIT))
    for name, val in dense.pack(rows).items():
        np.testing.assert_array_equal(val, d[name], err_msg=name)
    return dict(
        actions=p.key(d["actions"]),
        metrics=p.key(d["metrics"]),
        length=int(d["length"].sum()),
        end=p.key(d["end"]),
    )


def worker(job):
    f, j, arm, recheck = job
    k = f, j, arm
    if not hasattr(worker, "env"):
        worker.env = layouts.make(N)
        worker.policies = {}
    env = worker.env
    path, receipt, audit = paths(*k)
    if receipt.exists():
        d, meta = read(k)
    else:
        p.check(not recheck, "Missing run")
        if arm not in worker.policies:
            worker.policies[arm] = policy(arm)
        ctrl = worker.policies[arm]
        with stream():
            rows = [run_one(env, f, j * dense.BATCH + i, arm, ctrl) for i in range(dense.BATCH)]
            moves = np.concatenate([r.pop("moves") for r in rows])
            d = dict(dense.pack(rows), moves=moves)
            check(d, *k)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as h:
            np.savez_compressed(h, **d)
        tmp.replace(path)
        meta = dict(
            key=list(k),
            design=p.digest(LOCK),
            data=p.digest(path),
            starts=trial.identities(d),
            weight=ctrl.base.weight_sha,
        )
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(receipt)
    if recheck and not audit.exists():
        with stream():
            result = replay(env, d, k)
        result["receipt"] = p.digest(receipt)
        tmp = audit.with_suffix(".writing")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(audit)
    return (*k, int(d["precise"].sum()), int(d["length"].sum()), int(d["misses"].sum()))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("operation", choices=("lock", "run", "replay"))
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--blocks", type=int, nargs="+", choices=range(10), default=list(range(10)))
    cfg = a.parse_args()
    if cfg.operation == "lock":
        p.check(not ROOT.exists(), "Evaluation exists")
        with LOCK.open("x") as fp:
            fp.write(json.dumps(design(), indent=2) + "\n")
        print(verify())
    else:
        verify()
        jobs = [
            (f, j, m, cfg.operation == "replay")
            for j in cfg.blocks
            for f in layouts.FAMILIES
            for m in MODES
        ]
        p.check(len(set(jobs)) == len(jobs), "Duplicate")
        start = time.monotonic()
        with multiprocessing.get_context("forkserver").Pool(cfg.workers) as pool:
            for i, row in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(
                    f"{i}/{len(jobs)}",
                    cfg.operation,
                    *row,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
