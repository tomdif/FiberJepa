"""Evaluate all three schedules on new pairs and verify outcomes by fresh replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.evaluate import save_result, solve_batch

from .deadline_lock import LIMIT, OUT, SCHEDULES, config, filename, lock, policy
from .exploration import trial
from .transcript import FITS, check, emit, read
from .transfer import BATCH, GOAL, SEED, pool, receipt, setup
from .windows import SIZES, Entries


def collect(actor, db):
    p = db.panel
    records = []
    with pool(p, BATCH[p]) as envs:
        for j in range(0, SIZES[p], BATCH[p]):
            part, _ = solve_batch(
                actor,
                db,
                db.rows[j : j + BATCH[p]],
                SEED[p] + j,
                d=GOAL,
                budget=LIMIT[p],
                commit=5,
                history=False,
                save_actions=True,
                pool=envs,
            )
            records.extend(part)
    for j, r in enumerate(records):
        check(r["row"] == int(db.rows[j]), "Position")
        r["row"] = int(db.arr["row"][j])
    return records


def replay(db, records):
    p = db.panel
    check(len(records) == SIZES[p], "Missing attempts")
    with pool(p, BATCH[p]) as envs:
        for j, r in enumerate(records):
            check(
                all(r[k] == int(db.arr[k][j]) for k in ("row", "episode", "start")),
                "Different task",
            )
            hit = trial(r, 2, LIMIT[p])
            env = envs[j % len(envs)]
            db.configure(env, int(db.rows[j]), GOAL, SEED[p] + j)
            for i, u in enumerate(np.asarray(r["actions"], dtype="<f4"), 1):
                _, _, done, trunc, _ = env.step(u.astype(np.float64))
                check(done == (i == hit) and not trunc, f"Replay mismatch at position {j}")


@torch.inference_mode()
def run(mode, panel, seeds, methods, dest):
    setup()
    data, key = lock(mode == "run")
    db = Entries(panel)
    check(data["panels"][panel]["source"] == db.digest, "Wrong cache")
    for seed in seeds:
        for method in methods:
            file = dest / filename(panel, seed, method)
            receipt_path = file.with_suffix(".verified.json")
            cfg = config(data, key, panel, seed, method)
            if not file.exists():
                check(mode == "run" and not receipt_path.exists(), "Missing result")
                actor = policy(method, seed, data["choice"])
                check(actor.meta == cfg["policy"], "Wrong policy")
                rec = collect(actor, db)
                check(not file.exists(), "Collision")
                save_result(file, dict(config=cfg, records=rec))
                del actor
            trace = read(file)
            check(trace["config"] == cfg, "Recorded configuration differs")
            rows = trace["records"]
            replay(db, rows)
            emit(
                receipt_path, receipt(file, key, rows), mode == "run" and not receipt_path.exists()
            )
            check(lock()[1] == key, "Changed study")
            print(panel, seed, method, "replayed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "verify"))
    p.add_argument("panel", choices=SIZES)
    p.add_argument("--seeds", type=int, nargs="+", choices=FITS, default=FITS)
    p.add_argument("--methods", choices=SCHEDULES, nargs="+", default=SCHEDULES)
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
