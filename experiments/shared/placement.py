"""Compare timing costs in the development simulator, with identical inputs and search."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.placement import TRIALS, install

from .transcript import FITS, ROOT, check, read
from .transfer import PUSH, Endpoints, collect, config, replay, setup
from .transfer_methods import agent
from .turn_return import Arcs

OUT = ROOT / "placement"
PANELS = ("archived", "composed")


@torch.inference_mode()
def run(panel, seeds, methods, device, dest):
    from fiber.evaluate import save_result

    setup()
    db = Arcs("practice") if panel == "composed" else Endpoints(PUSH, True)
    for s in seeds:
        for k in methods:
            actor = install(agent("unified", s, device), k)
            cfg = config(db, actor, k, "development")
            cfg.update(panel=panel)
            p = dest / panel / str(s) / (k + ".json")
            if not p.exists():
                rec = collect(db, actor, len(db.rows))
                check(not p.exists(), "Collision")
                save_result(p, dict(config=cfg, records=rec))
            obj = read(p)
            check(obj["config"] == cfg, "Changed configuration")
            rows = obj["records"]
            replay(db, rows, len(db.rows))
            f = np.asarray([r["first_hit"] for r in rows])
            print(
                panel,
                s,
                k,
                "replayed",
                len(f),
                [int(((f > 0) & (f <= t)).sum()) for t in (25, 50, 75, 90)],
                round(np.where(f, f, 90).mean(), 4),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--methods", nargs="+", choices=TRIALS, default=tuple(TRIALS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
