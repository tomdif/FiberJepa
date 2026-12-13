"""Examine other retry schedules using the 128 long practice pairs only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.evaluate import save_result
from fiber.second_chance import TRIALS, build

from .transcript import FITS, ROOT, check, read
from .transfer import PUSH, Endpoints, collect, config, replay, setup
from .transfer_methods import weights

OUT = ROOT / "cadence"


@torch.inference_mode()
def run(methods, seeds, device, dest):
    setup()
    db = Endpoints(PUSH, True)
    for seed in seeds:
        for name in methods:
            actor = build(weights("unified", seed), device, name)
            spec = config(db, actor, name, "development")
            path = dest / str(seed) / (name + ".json")
            if not path.exists():
                rec = collect(db, actor, len(db.rows))
                save_result(path, dict(config=spec, records=rec))
            doc = read(path)
            check(doc["config"] == spec, "Existing data")
            rec = doc["records"]
            replay(db, rec, len(db.rows))
            h = np.array([r["first_hit"] for r in rec])
            print(
                seed,
                name,
                "replayed",
                len(h),
                [int(((h > 0) & (h <= t)).sum()) for t in (25, 50, 70, 75, 90)],
                round(np.where(h, h, 90).mean(), 4),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", choices=TRIALS, default=tuple(TRIALS))
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
