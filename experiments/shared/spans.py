"""One controller and both practice panels for ten commands per observation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.spans import OPTIONS, build

from .interval import collect
from .placement import PANELS
from .transcript import FITS, ROOT, check, read
from .transfer import PUSH, Endpoints, replay, setup
from .transfer_methods import weights
from .turn_return import Arcs

OUT = ROOT / "spans"


def config(policy, panel, method, source):
    return dict(
        panel=panel,
        budget=90,
        offset=75,
        commit=10,
        history=False,
        batch=16,
        seed=585681513,
        policy=policy,
        variant=method,
        source=source,
        lock="development",
    )


@torch.inference_mode()
def run(panel, seeds, methods, device, dest):
    from fiber.evaluate import save_result

    setup()
    db = Arcs("practice") if panel == "composed" else Endpoints(PUSH, True)
    for s in seeds:
        for k in methods:
            actor = build(weights("unified", s), device, k)
            cfg = config(actor.meta, panel, k, db.digest)
            p = dest / panel / str(s) / (k + ".json")
            if not p.exists():
                rows = collect(actor, db, 90)
                check(not p.exists(), "Collision")
                save_result(p, dict(config=cfg, records=rows))
            obj = read(p)
            check(obj["config"] == cfg, "Changed configuration")
            replay(db, obj["records"], len(db.rows))
            f = np.array([r["first_hit"] for r in obj["records"]])
            print(
                panel,
                s,
                k,
                "replayed",
                len(f),
                [int(((f > 0) & (f <= t)).sum()) for t in (30, 50, 75, 90)],
                round(np.where(f, f, 90).mean(), 4),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--methods", nargs="+", choices=OPTIONS, default=tuple(OPTIONS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
