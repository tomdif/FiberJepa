"""Measure joint motor transfer on all existing sparse-feedback starts."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from fiberjepa import kinematics, motor

from . import chunk, kinetic, trial
from . import chunk_study as base
from . import protocol as p

ROOT = p.ROOT / "kinetic"
LOCK = Path("benchmarks/packing/kinetic.json")
METHODS = ("joint", "numeric", "physical")
SIZES = base.SIZES


def file(name):
    return kinetic.SYSTEM.with_name(f"response_{name}_s0.pt")


def spec():
    files = [
        __file__,
        kinetic.__file__,
        "fiberjepa/kinematics.py",
        "fiberjepa/motor.py",
        "fiberjepa/motor_stream.py",
        *sorted(Path("fiber/multimodal").glob("*.py")),
    ]
    inputs = {str(Path(path).resolve().relative_to(Path.cwd())): p.digest(path) for path in files}
    hashes = {m: p.digest(file(m)) for m in METHODS}
    p.check(p.digest(kinetic.SYSTEM) == kinetic.SHA, "Wrong combined model")
    return dict(
        parent=base.verify(),
        files=inputs,
        system=kinetic.SHA,
        motor=hashes,
        seed=0,
        rounds=3,
        sizes=list(SIZES),
        methods=list(METHODS),
        primary=["joint", "numeric", 16, "tasks2to5", "saved"],
    )


@lru_cache
def design():
    return json.loads(LOCK.read_text())


def verify():
    p.check(design() == spec(), "Changed protocol or weights")
    return p.digest(LOCK)


def weight(name):
    return design()["motor"][name]


@lru_cache
def agent(name):
    torch.set_num_threads(1)
    system = kinematics.load_system(kinetic.SYSTEM, sha256=kinetic.SHA)
    f = file(name)
    p.check(p.digest(f) == weight(name), "Changed response")
    d = torch.load(f, map_location="cpu", weights_only=True)
    cfg = d["config"]
    p.check(
        cfg["mode"] == name and cfg["seed"] == 0 and cfg["steps"] == 24576 and cfg["group"] == 96,
        "Wrong control",
    )
    if name == "joint":
        torch.testing.assert_close(system.motor.state_dict(), d["weights"], atol=0, rtol=0)
    else:
        net = motor.Motor(name)
        net.load_state_dict(d["weights"], strict=True)
        system.motor = net.eval()
    return system


def planner(m, n):
    return kinetic.Planner(n, agent(m), design()["rounds"])


def paths(m, n, g, t):
    f = ROOT / f"cube{n}" / m / f"{g}_{t}"
    return tuple(f.with_suffix(s) for s in (".npz", ".json", ".replay"))


def read(key):
    path, receipt, _ = paths(*key)
    h = json.loads(receipt.read_text())
    p.check(
        h["key"] == list(key)
        and h["design"] == p.digest(LOCK)
        and h["weight"] == weight(key[0])
        and h["data"] == p.digest(path),
        "Wrong episode receipt",
    )
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    base.check(d, *key)
    p.check(
        h["starts"] == trial.identities(d) and np.isfinite(d["prediction"]).all(), "Bad observation"
    )
    return d, h


def recover(key, d):
    m, n, g, t = key
    actor = planner(m, n)
    for i, inputs in enumerate(trial.split_arrays(d, "inputs", "queries")):
        actor.reset()
        seq = [actor(obs, d["goal"][i]) for obs in inputs]
        a, k, miss, fc = [np.stack(x) for x in zip(*seq, strict=True)]
        np.testing.assert_array_equal(a, trial.split_arrays(d, "chunks", "queries")[i])
        np.testing.assert_array_equal(fc, trial.split_arrays(d, "prediction", "queries")[i])
        length = d["length"][i]
        np.testing.assert_array_equal(
            k.reshape(-1, 2)[:length], trial.split_arrays(d, "selection", "length")[i]
        )
        p.check(miss.ravel()[length - 1] == d["misses"][i], "Changed decisions")


def emit(path, meta):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(job):
    key, op = job
    m, n, g, t = key
    data, receipt, audit = paths(*key)
    if receipt.exists():
        d, _ = read(key)
    else:
        p.check(op == "run", "Missing commands")
        a = planner(m, n)
        env = trial.fixture(n)
        d = base.pack([chunk.episode(env, n, g, t, i, base.SPLIT, a) for i in range(10)], m)
        base.check(d, *key)
        data.parent.mkdir(parents=True, exist_ok=True)
        tmp = data.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **d)
        tmp.replace(data)
        emit(
            receipt,
            dict(
                key=list(key),
                design=p.digest(LOCK),
                weight=weight(m),
                data=p.digest(data),
                starts=trial.identities(d),
            ),
        )
    if op == "replay" and not audit.exists():
        base.physics(trial.fixture(n), key, d)
        emit(audit, base.stamp(d, receipt))
    if op == "proposals":
        recover(key, d)
        emit(
            data.with_suffix(".reconstructed"),
            dict(base.stamp(d, receipt), prediction=p.key(d["prediction"]), weight=weight(m)),
        )
    return *key, int(d["solved"].sum()), int(d["length"].sum()), int(d["misses"].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("lock", "run", "replay", "proposals"))
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.op == "lock":
        p.check(not ROOT.exists(), "Already run")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
    else:
        verify()
        groups = p.GROUPS[:1] if args.op == "proposals" else p.GROUPS
        jobs = [
            ((m, n, g, t), args.op)
            for n in args.sizes
            for g in groups
            for t in range(1, 6)
            for m in args.methods
        ]
        p.check(len(set(jobs)) == len(jobs) and jobs, "Duplicate")
        start = time.monotonic()
        with multiprocessing.get_context("forkserver").Pool(args.workers) as pool:
            for i, row in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(
                    f"{i}/{len(jobs)}",
                    args.op,
                    *row,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
