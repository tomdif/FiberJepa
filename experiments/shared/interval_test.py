"""Run the frozen ten-command check and independently replay every recorded control."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .horizon_report import TASKS
from .interval import collect, make
from .interval_lock import ARMS, OUT, config, lock, names, relative
from .transcript import FITS, check, emit, read
from .transfer import STEPS, receipt, replay, setup
from .windows import SIZES, Entries


def public(actor, db, cfg):
    from fiber.evaluate import solve_batch

    from .horizon import pool

    n = cfg["batch"]
    check(len(db.rows) == 50 and cfg["offset"] == db.offset, "Public boundaries")
    results = []
    with pool(db.task) as envs:
        for j in range(0, len(db.rows), n):
            records, _ = solve_batch(
                actor,
                db,
                db.rows[j : j + n],
                cfg["seed"] + j,
                d=db.offset,
                budget=cfg["budget"],
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=envs,
            )
            results.extend(records)
    return results


@torch.inference_mode()
def run(mode, panel, seeds, methods, dest):
    from fiber.evaluate import save_result

    setup()
    data, key = lock(True)
    if panel in TASKS:
        from .horizon import Images
        from .horizon import replay as replay_public

        db = Images(panel)
    else:
        db = Entries(panel)
        check(data["panels"][panel]["source"] == db.digest, "Input cache")
    for seed in seeds:
        for k in methods or names(panel):
            cfg = config(data, key, panel, seed, k)
            path = dest / relative(panel, seed, k)
            proof = path.with_suffix(".verified.json")
            if not path.exists():
                check(mode == "run" and not proof.exists(), "Missing trace")
                actor = make(cfg["method"], seed, "cuda")
                check(actor.meta == cfg["policy"] and actor.step == cfg["commit"], "Policy")
                rows = (
                    public(actor, db, cfg) if panel in TASKS else collect(actor, db, STEPS[panel])
                )
                check(not path.exists(), "Collision")
                save_result(path, dict(config=cfg, records=rows))
                del actor
            saved = read(path)
            check(saved["config"] == cfg, "Settings")
            rows = saved["records"]
            if panel in TASKS:
                replay_public(db, rows)
            else:
                replay(db, rows, SIZES[panel])
            emit(proof, receipt(path, key, rows), mode == "run" and not proof.exists())
            check(lock()[1] == key, "Study changed")
            print(panel, seed, k, "replayed", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("panel", choices=(*SIZES, *TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--methods", nargs="+", choices=ARMS)
    parser.add_argument("--dest", type=Path, default=OUT)
    run(**vars(parser.parse_args()))
