"""Exercise native replay on practice or pilot cases only. Never write grades."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from fiber.combined import _assemble
from fiber.secants import TRIALS

from . import arrangements
from . import combined_panels as panels
from . import combined_rooms as rooms
from .combined_stream import WEIGHT
from .transcript import check
from .transfer import setup


def pilot(env, p):
    rows, frames = [], []
    if p in ("push", "coupled"):
        data = arrangements.read_cases("practice")
        for r in data[::64]:
            x, y, _ = arrangements.witness(
                env, r["seed"], np.array(r["initial"]), np.array(r["path"]), np.array(r["goal"])
            )
            rows.append(r)
            frames.append([x, y])
    else:
        for j in range(4):
            rng = np.random.default_rng([rooms.SEEDS[p] + 1, j])
            row = rooms.route(p, rng, j, False)
            _, rgb = rooms.witness(env, p, row)
            row["frames"] = [panels.sha(x.tobytes()) for x in rgb]
            rows.append(row)
            frames.append(rgb)
    return rows, np.stack(frames)


@contextmanager
def case(p):
    if p in ("cube", "reacher"):
        from fiber.data import Archive

        from .confirm import Cached
        from .develop import starts
        from .sampling import frames

        with Archive(p) as db:
            ids = starts(db, n=4)
            table = [
                dict(
                    episode=int(db.episodes.ep[i]),
                    start=int(db.episodes.st[i]),
                    row=int(i),
                    current=x,
                    goal=y,
                    group="pilot",
                )
                for i, x, y in zip(ids, frames(db, ids), frames(db, ids + 25), strict=True)
            ]
            yield Cached(db, table), table
    else:
        with panels.pool(p, 1, False) as envs:
            rows, images = pilot(envs[0], p)
        yield panels.Constructed(p, rows, images), rows


@torch.inference_mode()
def run(tasks, search):
    setup()
    for p in tasks:
        with case(p) as (db, table), patch.object(panels, "draw", return_value=table):
            check(len(db.rows) == 4, "Use the pilot only")
            for t in (5, 10):
                actor = _assemble(WEIGHT, "cpu", t, search)
                records = panels.collect(actor, db, p)
                panels.replay(db, records, p)
                print("Replayed pilot", p, t, len(records), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", choices=panels.PANELS, nargs="+")
    cli.add_argument("--search", choices=list(TRIALS), default="four")
    run(**vars(cli.parse_args()))
