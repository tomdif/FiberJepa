"""Choose a ten-command schedule on practice pairs only."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fiber.interval import TRIALS, build

from .transcript import FITS, ROOT, check, read
from .transfer import BATCH, GOAL, SEED, STEPS, Endpoints, N, pool, replay, setup
from .transfer_methods import agent, weights
from .unified_public import HeldFrame

OUT = ROOT / "interval"
METHODS = (*TRIALS, "held_frame", "regular")


def make(method, seed, device):
    if method in TRIALS:
        return build(weights("unified", seed), device, method)
    check(method in ("regular", "held_frame"), "Unknown control")
    who = agent("unified", seed, device)
    return HeldFrame(who) if method == "held_frame" else who


def collect(actor, db, limit):
    from fiber.evaluate import solve_batch

    p = db.panel
    n = len(db.rows)
    records = []
    with pool(p, BATCH[p]) as group:
        for j in range(0, n, BATCH[p]):
            rows, _ = solve_batch(
                actor,
                db,
                db.rows[j : j + BATCH[p]],
                SEED[p] + j,
                d=GOAL,
                budget=limit,
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=group,
            )
            records.extend(rows)
    for j, item in enumerate(records):
        check(item["row"] == int(db.rows[j]), "Task order")
        item["row"] = int(db.arr["row"][j])
    return records


@torch.inference_mode()
def run(methods, panel, seeds, device, dest):
    from fiber.evaluate import save_result

    setup()
    db = Endpoints(panel, True)
    for s in seeds:
        for method in methods:
            who = make(method, s, device)
            path = dest / panel / str(s) / (method + ".json")
            cfg = dict(
                policy=who.meta,
                variant=method,
                panel=panel,
                offset=GOAL,
                batch=BATCH[panel],
                budget=STEPS[panel],
                source=db.digest,
                history=False,
                seed=SEED[panel],
                commit=who.step,
            )
            if not path.exists():
                raw = collect(who, db, STEPS[panel])
                save_result(path, dict(config=cfg, records=raw))
            obj = read(path)
            check(obj["config"] == cfg, "Different configuration")
            rows = obj["records"]
            replay(db, rows, len(db.rows))
            print(
                panel, s, method, "replayed", len(rows), sum(r["success"] for r in rows), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=N)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
