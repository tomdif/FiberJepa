"""Run a preregistered policy and replay each independent push. No intermediate grades."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .transcript import FITS, check, emit, read, sha
from .transfer import pool, receipt, setup
from .turn_lock import METHODS, OUT, N, config, filename, lock
from .turn_methods import E5, make
from .turn_return import BATCH, BUDGET, GOAL, Arcs


def commands(item, index, method):
    check(
        (item["episode"], item["start"], item["row"]) == (index, 0, (GOAL + 1) * index), "Identity"
    )
    t = item["first_hit"]
    check(type(t) is int and 0 <= t <= BUDGET and bool(t) == item["success"], "Outcome")
    u = np.asarray(item["actions"], dtype="<f4")
    check(u.shape == (t or BUDGET, 2) and np.isfinite(u).all(), "Commands")
    check(method in E5 or np.abs(u).max() <= 1.000001, "Bounds")
    check(
        sha(np.pad(u, ((0, BUDGET - len(u)), (0, 0))).tobytes()) == item["actions_sha256"], "Digest"
    )
    return u


def replay(db, rows, k):
    check(len(rows) == len(db.rows), "Incomplete panel")
    with pool(db.panel, BATCH) as envs:
        for i, item in enumerate(rows):
            env = envs[i % BATCH]
            db.configure(env, int(db.rows[i]), GOAL, 0)
            for j, u in enumerate(commands(item, i, k), 1):
                _, _, term, stop, _ = env.step(u.astype(float))
                check(not stop and term == (j == item["first_hit"]), f"Replay at {i} step {j}")


@torch.inference_mode()
def run(mode, seeds, methods, dest):
    from fiber.evaluate import save_result

    from .interval import collect

    setup()
    check(
        all(k in E5 for k in methods) or not set(E5).intersection(methods), "Separate E5 processes"
    )
    test = mode != "smoke"
    if test:
        data, key = lock(mode == "run")
    db = Arcs("independent" if test else "practice")
    if test:
        check(db.digest == data["source"] and len(db.rows) == N, "Cases")
    else:
        db.rows = db.rows[:BATCH]
    for s in seeds:
        for k in methods:
            if not test:
                actor = make(k, s, "cuda")
                replay(db, collect(actor, db, BUDGET), k)
                print(k, s, "practice verified", len(db.rows), flush=True)
                continue
            cfg = config(data, key, k, s)
            path = dest / filename(k, s)
            proof = path.with_suffix(".verified.json")
            if not path.exists():
                check(mode == "run" and not proof.exists(), "Missing trace")
                actor = make(k, s, "cuda")
                check(
                    actor.meta == cfg["policy"] and actor.step == actor.meta["commit"],
                    "Specification",
                )
                rows = collect(actor, db, BUDGET)
                check(not path.exists(), "Collision")
                save_result(path, dict(config=cfg, records=rows))
                del actor
            obj = read(path)
            check(obj["config"] == cfg, "Trial metadata")
            replay(db, obj["records"], k)
            emit(proof, receipt(path, key, obj["records"]), mode == "run" and not proof.exists())
            check(lock()[1] == key, "Changed policy")
            print(k, s, "replayed", len(obj["records"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "run", "replay"))
    p.add_argument("--seeds", nargs="+", choices=FITS, type=int, default=FITS)
    p.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
