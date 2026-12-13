"""Use only development data to examine time needed for image goals."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import save_result

from .controls import make, model_file
from .distance import LIMIT, OFFSET, SEED, panels
from .practice import initialize
from .transcript import FITS, ROOT, check, read

DEST = ROOT / "distance" / "development"


def load(name, seed, device="cuda"):
    if name in ("shared", "paths"):
        if name == "shared":
            return make("shared", seed, device)
        from .horizon import Extend

        return Extend(make("paths", seed, device))
    from fiber import milestones

    if name in milestones.TRIALS:
        return milestones.build(
            model_file("shared", seed).parent / f"mobility_{seed}.pt", device, name
        )
    from fiber.receding import build

    return build(model_file("shared", seed), device, name)


def perform(agent, db, rows):
    from fiber.evaluate import solve_batch

    from .confirm import pool

    records = []
    with pool("pusht", 16) as envs:
        for i in range(0, len(rows), 16):
            part, _ = solve_batch(
                agent,
                db,
                rows[i : i + 16],
                SEED + i,
                d=OFFSET,
                budget=LIMIT,
                commit=5,
                history=False,
                save_actions=True,
                pool=envs,
            )
            records.extend(part)
    return records


@torch.inference_mode()
def main(seed, names, device="cuda"):
    initialize()
    with Archive("pusht") as db:
        rows, _, families = panels(db)
        for name in names:
            agent = load(name, seed, device)
            path = DEST / str(seed) / (name + ".json")
            cfg = dict(
                task=db.task,
                policy=agent.meta,
                budget=LIMIT,
                offset=OFFSET,
                history=False,
                n=len(rows),
                batch=16,
                seed=SEED,
                variant=name,
                smoke=False,
            )
            if not path.exists():
                rec = perform(agent, db, rows)
                save_result(
                    path,
                    dict(config=cfg, records=rec, family=families[db.episodes.ep[rows]].tolist()),
                )
            raw = read(path)
            check(
                raw["config"] == cfg and [r["row"] for r in raw["records"]] == list(rows),
                "Stale result",
            )
            f = np.array([r["first_hit"] for r in raw["records"]])
            print(
                name,
                seed,
                [int(((f > 0) & (f <= i)).sum()) for i in (25, 50, 75, 90)],
                float(np.where(f, f, LIMIT).mean()),
                flush=True,
            )
            del agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, choices=FITS, default=0)
    parser.add_argument("--device", default="cuda")
    main(**vars(parser.parse_args()))
