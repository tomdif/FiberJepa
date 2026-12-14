"""Compare complete command chunks on paired OGBench episodes without inner feedback."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from . import analysis, chunk, impulse, trial
from . import protocol as p

LOCK = Path("benchmarks/packing/chunks.json")
ROOT = p.ROOT / "chunks"
METHODS = ("fiber", "state", "forward", "inverse", "gain", "fir", "single")
SPLIT = "replication"
SIZES = tuple(p.CAP)
CHECKS = ("inputs", "chunks", "prediction")


def weight(m):
    return p.digest(impulse.OUT) if m == "fir" else analysis.weight(m)


def spec():
    def stream(name):
        return [p.seed_for(g, t, i, name) for g in p.GROUPS for t in range(1, 6) for i in range(10)]

    seeds = stream(SPLIT)
    p.check(
        len(set(seeds)) == 400
        and not set(seeds).intersection(stream("evaluation") + stream("development")),
        "Reset overlap",
    )
    return dict(
        script=p.digest(__file__),
        code={
            f: p.digest(f)
            for f in (
                "experiments/packing/chunk.py",
                "experiments/packing/impulse.py",
                "configs/multi-data.json",
            )
        },
        weights={m: weight(m) for m in METHODS},
        original=trial.verify(),
        width=chunk.SIZE,
        sizes=list(SIZES),
        methods=list(METHODS),
        split=SPLIT,
        resets=p.key(np.asarray(seeds, dtype="<u4")),
        primary=dict(
            n=16, tasks=[2, 3, 4, 5], measure="commands_saved", left="fiber", right="inverse"
        ),
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == spec(), "Study drift")
    return p.digest(LOCK)


def paths(method, n, g, t):
    stem = ROOT / f"cube{n}" / method / f"{g}_{t}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".replay")


def pack(rows, method):
    if method == "single":
        return trial.pack(rows)
    grouped = trial.pack([{k: v for k, v in row.items() if k not in CHECKS} for row in rows])
    for k in CHECKS:
        grouped[k] = np.concatenate([r[k] for r in rows])
    return grouped


def check(d, m, n, g, t):
    trial.check_rows(d, n, g, t, SPLIT)
    if m == "single":
        p.check(not set(CHECKS).intersection(d), "Unexpected proposal")
        return
    b = chunk.SIZE
    nquery = d["queries"]
    total = nquery.sum()
    np.testing.assert_array_equal(nquery, (d["length"] + b - 1) // b)
    p.check(
        d["chunks"].shape == (total, b, 5)
        and d["chunks"].dtype == np.float32
        and abs(d["chunks"]).max() <= 1
        and d["inputs"].shape == (total, 19 + 9 * n)
        and d["prediction"].shape == (total, b, 7),
        "Proposals",
    )
    cuts = trial.split_arrays
    for a, u, q, h, init in zip(
        cuts(d, "actions", "length"),
        cuts(d, "chunks", "queries"),
        cuts(d, "inputs", "queries"),
        cuts(d, "moves", "n_moves"),
        d["initial"],
        strict=True,
    ):
        np.testing.assert_array_equal(a, u.reshape(-1, 5)[: len(a)])
        np.testing.assert_array_equal(init, q[0])
        p.check(not (h[:, 0] % b).any(), "Object choice inside chunk")


def read(key):
    path, receipt, _ = paths(*key)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(key)
        and meta["design"] == p.digest(LOCK)
        and meta["data"] == p.digest(path)
        and meta["weight"] == weight(key[0]),
        "Bad proposal or lock",
    )
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    check(d, *key)
    p.check(meta["starts"] == trial.identities(d), "Changed observation")
    return d, meta


def evaluate(env, key):
    m, n, g, t = key
    policy = trial.build("fiber", n) if m == "single" else chunk.Chunk(n, m)
    ctrl = policy if m == "single" else policy.ctrl
    p.check(ctrl.weight_sha == weight(m), "Wrong response")
    run = trial.episode if m == "single" else chunk.episode
    return pack([run(env, n, g, t, i, SPLIT, policy) for i in range(10)], m)


def stamp(d, path):
    out = dict(
        receipt=p.digest(path),
        actions=p.key(d["actions"]),
        steps=int(d["length"].sum()),
        solved=int(d["solved"].sum()),
        end=p.key(d["end"]),
    )
    if "inputs" in d:
        out.update(
            inputs=p.key(d["inputs"]), proposals=p.key(d["chunks"]), queries=int(d["queries"].sum())
        )
    return out


def physics(env, key, d):
    # No controller calls. Reconstruct the exact information available
    # before each burst and compare it to the stored observation.
    m, n, g, t = key
    if m == "single":
        trial.replay(env, d, n, g, t, SPLIT)
        return
    queries = trial.split_arrays(d, "inputs", "queries")
    for i, commands in enumerate(trial.split_arrays(d, "actions", "length")):
        x, goal = p.reset(env, n, p.seed_for(g, t, i, SPLIT), t)
        np.testing.assert_array_equal(goal, d["goal"][i])
        for j, u in enumerate(commands):
            if not j % chunk.SIZE:
                np.testing.assert_array_equal(x, queries[i][j // chunk.SIZE])
            x, ok, stop = p.step(env, u.copy())
            p.check(stop == (j + 1 == len(commands)), "Different first stop")
        p.check(ok == d["solved"][i] and p.key(x) == p.key(d["end"][i]), "Replay mismatch")


def proposals(key, d):
    # Optional stronger check. Predict the complete tape from just the
    # sparse observations, including unused proposals at termination.
    m, n, _, _ = key
    p.check(m != "single", "Single-step runs do not record inner states")
    actor = chunk.Chunk(n, m)
    for i, inputs in enumerate(trial.split_arrays(d, "inputs", "queries")):
        actor.reset()
        sequences = [actor(obs, d["goal"][i]) for obs in inputs]
        a, k, miss, fc = [np.stack(x) for x in zip(*sequences, strict=True)]
        np.testing.assert_array_equal(a, trial.split_arrays(d, "chunks", "queries")[i])
        np.testing.assert_array_equal(fc, trial.split_arrays(d, "prediction", "queries")[i])
        length = d["length"][i]
        np.testing.assert_array_equal(
            k.reshape(-1, 2)[:length], trial.split_arrays(d, "selection", "length")[i]
        )
        p.check(miss.ravel()[length - 1] == d["misses"][i], "Changed decisions")


def one(job):
    key, mode = job
    m, n, g, t = key
    data, receipt, audit = paths(*key)
    if receipt.exists():
        d, _ = read(key)
    else:
        p.check(mode == "run", "Missing commands")
        d = evaluate(trial.fixture(n), key)
        check(d, *key)
        data.parent.mkdir(parents=True, exist_ok=True)
        tmp = data.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **d)
        tmp.replace(data)
        meta = dict(
            key=list(key),
            design=p.digest(LOCK),
            weight=weight(m),
            data=p.digest(data),
            starts=trial.identities(d),
        )
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(receipt)
    if mode == "replay" and not audit.exists():
        physics(trial.fixture(n), key, d)
        tmp = audit.with_suffix(".tmp")
        tmp.write_text(json.dumps(stamp(d, receipt), indent=2) + "\n")
        tmp.replace(audit)
    if mode == "proposals":
        proposals(key, d)
        result = stamp(d, receipt)
        result.update(prediction=p.key(d["prediction"]), weight=weight(m))
        tmp = data.with_suffix(".pending")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(data.with_suffix(".reconstructed"))
    return m, n, g, t, int(d["solved"].sum()), int(d["length"].sum()), int(d["misses"].sum())


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("op", choices=("lock", "run", "replay", "proposals"))
    a.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    a.add_argument("--groups", type=int, nargs="+", choices=p.GROUPS, default=p.GROUPS)
    a.add_argument("--tasks", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    a.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    a.add_argument("--workers", type=int, default=1)
    cfg = a.parse_args()
    if cfg.op == "lock":
        p.check(not ROOT.exists(), "Existing records")
        with LOCK.open("x") as f:
            f.write(json.dumps(spec(), indent=2) + "\n")
        print(verify())
        return
    verify()
    jobs = [
        ((m, n, g, t), cfg.op)
        for n in cfg.sizes
        for g in cfg.groups
        for t in cfg.tasks
        for m in cfg.methods
        if cfg.op != "proposals" or m != "single"
    ]
    p.check(jobs and len(set(jobs)) == len(jobs), "Empty or duplicate cells")
    start = time.monotonic()
    with multiprocessing.get_context("forkserver").Pool(cfg.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(one, jobs), 1):
            print(f"{i}/{len(jobs)}", cfg.op, *row, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
