"""Check the optional approximation in actual closed-loop simulation on familiar goals."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.shared.transcript import FITS, ROOT, TASKS, check, emit, read
from experiments.shared.transfer import receipt, setup
from experiments.shared.transfer_lock import lock
from experiments.shared.transfer_methods import weights
from experiments.shared.unified_public import LONG
from fiber.bounded import controller
from fiber.evaluate import save_result, solve_batch

OUT = ROOT / "bounded"


def run_one(db, rows, seed, mode, dest, verify):
    from experiments.shared.confirm import pool as ordinary
    from experiments.shared.confirm import replay as standard
    from experiments.shared.horizon import pool as longer
    from experiments.shared.horizon import replay
    from fiber.hbench import BUDGET, LABEL

    task = db.task
    long = mode == "horizon"
    offset = LABEL[task] if long else 25
    limit = BUDGET[task] if long else 50
    who = controller(weights("unified", seed), "cuda")
    frozen, key = lock()
    origin = frozen["policies"][str(seed)]["unified"]
    check(origin["ckpt"] == who.meta["ckpt"], "Mismatched weights")
    cfg = dict(
        task=task,
        panel=mode,
        budget=limit,
        offset=offset,
        batch=10,
        history=False,
        variant="bounded",
        step=5,
        seed=42,
        registration=key,
        policy=who.meta,
    )
    path = dest / mode / task / (str(seed) + ".json")
    proof = path.with_suffix(".verified.json")
    if not path.exists():
        check(not verify and not proof.exists(), "Missing trace")
        context = longer(task) if long else ordinary(task, 10)
        records = []
        with context as group:
            for j in range(0, len(rows), 10):
                rec, _ = solve_batch(
                    who,
                    db,
                    rows[j : j + 10],
                    42 + j,
                    d=offset,
                    budget=limit,
                    commit=5,
                    history=False,
                    save_actions=True,
                    pool=group,
                )
                records.extend(rec)
        save_result(path, dict(config=cfg, records=records, calls=who.counts))
    obj = read(path)
    check(obj["config"] == cfg, "Changed setup")
    records = obj["records"]
    if long:
        replay(db, records)
    else:
        standard(db, rows, records, 42, 10, True)
    emit(proof, receipt(path, key, records), not verify and not proof.exists())
    print(mode, task, seed, len(records), "replayed", flush=True)


@torch.inference_mode()
def run(mode, seeds, dest, verify):
    setup()
    if mode == "horizon":
        from experiments.shared.horizon import Images

        for task in LONG:
            db = Images(task)
            for s in seeds:
                run_one(db, db.rows, s, mode, dest, verify)
    else:
        from fiber.data import Archive

        for task in TASKS:
            with Archive(task) as db:
                for s in seeds:
                    run_one(db, db.episodes.public(50, 42, 25), s, mode, dest, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("cold", "horizon"))
    p.add_argument("--seeds", type=int, nargs="+", choices=FITS, default=FITS)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
