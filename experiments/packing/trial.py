"""Run closed loop or replay the saved actions through unchanged physics.

One worker executes one block of ten episodes sequentially, using a fresh
reset for each episode. Each block has its own atomic output and receipt.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np

from . import protocol as p

METHODS = ("fiber", "affine", "state", "linear", "legacy")
LOCK = Path("benchmarks/packing/protocol.json")
FILES = tuple(
    [
        "experiments/packing/" + x + ".py"
        for x in ("control", "transport", "routes", "protocol", "trial")
    ]
    + ["fiber/multi/grip.py", "fiber/multi/policy.py", "benchmarks/artifacts/multi-models.json"]
)
STAGES = (
    "observe",
    "align",
    "lower",
    "close",
    "raise",
    "cross",
    "lower_for_drop",
    "release",
    "withdraw",
    "recover",
)


def protocol():
    return dict(
        groups=list(p.GROUPS),
        limit={str(k): v for k, v in p.CAP.items()},
        methods=list(METHODS),
        tasks=5,
        episodes=10,
        source=p.REV,
        versions=p.VERSIONS,
        code={k: p.digest(k) for k in FILES},
        seed_digest=p.key(
            np.asarray(
                [p.seed_for(g, t, i) for g in p.GROUPS for t in range(1, 6) for i in range(10)],
                dtype="<u4",
            )
        ),
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == protocol(), "Source or design drift")
    return p.digest(LOCK)


def files(method, n, group, t, split):
    stem = p.ROOT / split / method / f"cube{n}" / f"{group}_{t}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".replay")


def build(method, n):
    from .control import Feedback
    from .transport import Transport

    return Feedback(n) if method == "legacy" else Transport(n, method)


@lru_cache(maxsize=1)
def fixture(n):
    return p.make(n)


def episode(env, n, g, t, i, split, model):
    seed = p.seed_for(g, t, i, split)
    x, goal = p.reset(env, n, seed, t)
    initial = x.copy()
    model.reset()
    acts = []
    log = []
    for step in range(1, p.CAP[n] + 1):
        command = np.clip(model(x.copy(), goal.copy()), -1, 1).astype(np.float32)
        x, ok, stop = p.step(env, command)
        acts.append(command)
        log.append((STAGES.index(model.stage), model.block))
        if stop:
            break
    p.check(stop and (ok or step == p.CAP[n]), "Early termination")
    actions = np.stack(acts)
    # Preserve the proposed destinations, including every temporary move.
    moves = np.asarray(
        [
            [
                a["step"],
                a["block"],
                int(a["temporary"]),
                *a["source"],
                *a["dest"],
                a["yaw"],
                a.get("leave", a["yaw"]),
            ]
            for a in model.log
        ],
        np.float64,
    )
    return dict(
        seed=seed,
        initial=initial,
        goal=goal,
        end=x,
        solved=ok,
        length=step,
        misses=model.grasp_misses,
        actions=actions,
        selection=np.asarray(log, np.uint8),
        moves=moves,
        n_moves=len(moves),
    )


def pack(rows):
    return {
        k: (np.concatenate if k in ("actions", "selection", "moves") else np.stack)(
            [d[k] for d in rows]
        )
        for k in rows[0]
    }


def split_arrays(d, k, size):
    return np.split(d[k], np.cumsum(d[size])[:-1])


def identities(d):
    return [p.key(x, y) for x, y in zip(d["initial"], d["goal"], strict=True)]


def check_rows(d, n, g, t, split):
    p.check(d["seed"].tolist() == [p.seed_for(g, t, i, split) for i in range(10)], "Wrong resets")
    p.check(
        d["initial"].shape == d["end"].shape == (10, 19 + 9 * n) and d["goal"].shape == (10, n, 3),
        "State shape",
    )
    p.check(
        d["length"].shape == d["solved"].shape == d["n_moves"].shape == d["misses"].shape == (10,),
        "Missing rows",
    )
    p.check(all(np.isfinite(v).all() for v in d.values()), "Non-finite data")
    p.check(
        d["solved"].dtype == np.bool_
        and (d["length"] > 0).all()
        and (d["length"] <= p.CAP[n]).all()
        and (d["length"][~d["solved"]] == p.CAP[n]).all(),
        "Time budget",
    )
    p.check(
        d["actions"].shape == (d["length"].sum(), 5)
        and d["actions"].dtype == np.float32
        and np.abs(d["actions"]).max() <= 1,
        "Action tape",
    )
    p.check(
        d["selection"].shape == (len(d["actions"]), 2)
        and np.all(d["selection"] < [len(STAGES), n]),
        "Stage tape",
    )
    p.check(
        d["moves"].shape == (d["n_moves"].sum(), 11)
        and (d["n_moves"] > 0).all()
        and (d["misses"] >= 0).all(),
        "Move ledger",
    )
    for a, length, missed in zip(
        split_arrays(d, "moves", "n_moves"), d["length"], d["misses"], strict=True
    ):
        p.check(
            a[0, 0] >= 0
            and a[-1, 0] < length
            and np.all(np.diff(a[:, 0]) > 0)
            and missed <= len(a),
            "Invalid move index",
        )
        p.check(
            np.isin(a[:, 1], range(n)).all() and np.isin(a[:, 2], [0, 1]).all(), "Invalid selection"
        )


def read(args):
    method, n, g, t, split = args
    path, receipt, _ = files(*args)
    rec = json.loads(receipt.read_text())
    p.check(
        rec["design"] == p.digest(LOCK)
        and rec["data"] == p.digest(path)
        and rec["key"] == list(args),
        "Block receipt mismatch",
    )
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    check_rows(d, n, g, t, split)
    p.check(identities(d) == rec["starts"], "Corrupt reset")
    return d, rec


def replay(env, d, n, g, t, split):
    # Do not construct a controller. Do not supply any simulator state from disk.
    tapes = split_arrays(d, "actions", "length")
    for i, a in enumerate(tapes):
        x, goal = p.reset(env, n, p.seed_for(g, t, i, split), t)
        p.check(p.key(x, goal) == p.key(d["initial"][i], d["goal"][i]), "Replay reset drift")
        for j, u in enumerate(a):
            x, ok, stop = p.step(env, u)
            p.check(stop == (j == len(a) - 1), "Different stopping time")
        p.check(ok == d["solved"][i] and p.key(x) == p.key(d["end"][i]), "Replay outcome drift")
    return dict(
        end=p.key(d["end"]),
        actions=p.key(d["actions"]),
        steps=int(d["length"].sum()),
        solved=int(d["solved"].sum()),
    )


def worker(job):
    args, recheck = job
    method, n, g, t, split = args
    path, receipt, audit = files(*args)
    if (audit if recheck else receipt).exists():
        d, rec = read(args)
        return method, n, g, t, int(d["solved"].sum()), int(d["length"].sum()), "existing"
    env = fixture(n)
    if recheck:
        d, rec = read(args)
        result = replay(env, d, n, g, t, split)
        result["receipt"] = p.digest(receipt)
        out = audit
    else:
        model = build(method, n)
        d = pack([episode(env, n, g, t, i, split, model) for i in range(10)])
        check_rows(d, n, g, t, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **d)
        tmp.replace(path)
        result = dict(
            key=list(args),
            weight=model.weight_sha,
            size=model.size,
            torch=metadata.version("torch"),
            design=p.digest(LOCK),
            starts=identities(d),
            data=p.digest(path),
        )
        out = receipt
    temp = out.with_suffix(".writing")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(out)
    return (
        method,
        n,
        g,
        t,
        int(d["solved"].sum()),
        int(d["length"].sum()),
        "replay" if recheck else "run",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["lock", "run", "replay"])
    parser.add_argument(
        "--sizes", nargs="+", type=int, choices=p.CAP, default=list(reversed(p.CAP))
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--groups", nargs="+", type=int, choices=p.GROUPS, default=list(p.GROUPS))
    parser.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6))
    )
    parser.add_argument(
        "--split", choices=["evaluation", "development", "replication"], default="evaluation"
    )
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if a.operation == "lock":
        with LOCK.open("x") as f:
            json.dump(protocol(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    if a.operation == "run":
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from .control import MODES

        p.check(set(METHODS) == set(MODES) | {"legacy"}, "Unhandled model")
    jobs = [
        ((m, n, g, t, a.split), a.operation == "replay")
        for n in a.sizes
        for m in a.methods
        for g in a.groups
        for t in a.tasks
    ]
    p.check(len(set(jobs)) == len(jobs), "Duplicate block")
    start = time.monotonic()
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(processes=a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(f"{i}/{len(jobs)}", *row, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
