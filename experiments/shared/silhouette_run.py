"""Execute predeclared cells. Reopen every action log and replay from a new reset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from fiber.evaluate import save_result

from . import silhouette_panels as env
from .silhouette_lock import NAME, STEPS, arms, config, filename, lock, signature
from .silhouette_models import make
from .transcript import FITS, ROOT, check, emit, read
from .transfer import receipt, setup


@torch.inference_mode()
def run(panels, steps, methods, seeds, verify, dest):
    setup()
    study, key = lock()
    dest = dest or ROOT / NAME
    for p in panels or env.PANELS:
        check(p in env.PANELS, "Wrong study")
        use = arms(p) if not methods else methods
        check(set(use) <= set(arms(p)) and len(set(use)) == len(use), "Unknown or repeated method")
        with env.scene(p) as db:
            for s in seeds:
                for t in steps:
                    for k in use:
                        location = dest / filename(p, t, k, s)
                        proof = location.with_suffix(".verified.json")
                        start = time.monotonic()
                        spec = config(study, key, p, t, k, s)
                        if not location.exists():
                            check(not verify and not proof.exists(), "Missing records")
                            actor = make(k, s, t, study["weights"])
                            check(signature(actor.meta) == spec["policy"], "Controller mismatch")
                            records = env.collect(actor, db, p)
                            check(not location.exists(), "Log collision")
                            save_result(location, dict(config=spec, records=records))
                        log = read(location)
                        check(log["config"] == spec, "Trace identity")
                        env.replay(db, log["records"], p)
                        emit(
                            proof,
                            receipt(location, key, log["records"]),
                            not verify and not proof.exists(),
                        )
                        print(
                            "verified",
                            NAME,
                            p,
                            s,
                            t,
                            k,
                            len(db.rows),
                            round(time.monotonic() - start, 2),
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=env.PANELS)
    p.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--dest", type=Path)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
