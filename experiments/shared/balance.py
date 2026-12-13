"""Development-only regression check across tasks, contacts and joint angles."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import save_result
from fiber.mobility import Settings, policy

from . import offprefix, strain
from .confirm import collect, replay
from .develop import starts
from .practice import Scenes, initialize
from .transcript import FITS, ROOT, TASKS, check, counts, read

FOLDER = ROOT / "balance"
PANELS = (*TASKS, "geometry", "angles", "extension")
SEED = 867254
BATCH = 16


def agent(name, seed, device):
    if name == "shared":
        from .controls import make

        return make(name, seed, device)
    if name == "skip":
        from fiber.receding import build

        return build(Path(f"models/shared/tracker_shared_full_{seed}_local.pt"), device, "medium")
    path = Path(f"models/shared/mobility_{seed}.pt")
    if name == "straight":
        return policy(path, device, "medium", Settings(straight=True))
    return policy(path, device, name)


@contextmanager
def development(panel):
    check(panel in PANELS, "Development only")
    if panel == "geometry":
        scene = Scenes("practice")
        yield scene, scene.rows
    else:
        task = {"angles": "reacher", "extension": "pusht"}.get(panel, panel)
        with Archive(task) as db:
            if panel == "angles":
                rows = strain.panels(db)[0]
            elif panel == "extension":
                rows = offprefix.panels(db)[0]
            else:
                rows = starts(db)
            yield db, rows


def attempt(db, rows, panel, actor, seed, name):
    cfg = dict(
        task=db.task,
        panel=panel,
        batch=BATCH,
        n=len(rows),
        budget=50,
        offset=25,
        history=False,
        variant=name,
        seed=SEED,
        policy=actor.meta,
    )
    path = FOLDER / str(seed) / name / (panel + ".json")
    if not path.exists():
        rec = collect(actor, db, rows, SEED, BATCH)
        save_result(
            path, dict(config=cfg, records=rec, summary=counts([r["first_hit"] for r in rec]))
        )
    item = read(path)
    check(item["config"] == cfg, "Stale settings")
    replay(db, rows, item["records"], SEED, BATCH, True)
    f = np.array([r["first_hit"] for r in item["records"]])
    print(
        panel,
        name,
        seed,
        "replayed",
        len(f),
        int(((f > 0) & (f <= 25)).sum()),
        int((f > 0).sum()),
        float(np.where(f, f, 50).mean()),
        flush=True,
    )


@torch.inference_mode()
def run(seed, names, device, panels):
    initialize()
    agents = {name: agent(name, seed, device) for name in names}
    for panel in panels:
        with development(panel) as (db, rows):
            for name, actor in agents.items():
                attempt(db, rows, panel, actor, seed, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, choices=FITS, default=0)
    run(**vars(p.parse_args()))
