"""Run each fixed controller once per start and require independent replay."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from fiber.evaluate import save_result

from .combined_lock import METHODS, OUT, STEPS, arms, config, filename, lock, make
from .combined_panels import PANELS, collect, replay, scene
from .transcript import FITS, check, emit, read
from .transfer import receipt, setup


@torch.inference_mode()
def run(panels, steps, methods, seeds, verify, dest):
    setup()
    study, key = lock()
    for p in panels:
        options = arms(p, study["selected"])
        which = [k for k in options if k in methods]
        check(which, f"No specified methods for {p}")
        with scene(p) as db:
            for s in seeds:
                for t in steps:
                    for k in which:
                        start = time.monotonic()
                        location = dest / filename(p, t, k, s)
                        proof = location.with_suffix(".verified.json")
                        spec = config(study, key, p, t, k, s)
                        if not location.exists():
                            check(not verify and not proof.exists(), "Missing trace")
                            actor = make(k, s, t, study["selected"])
                            check(actor.meta == spec["policy"] and actor.step == t, "Policy")
                            records = collect(actor, db, p)
                            check(not location.exists(), "Trace collision")
                            save_result(location, dict(config=spec, records=records))
                        saved = read(location)
                        check(saved["config"] == spec, "Mismatched provenance")
                        replay(db, saved["records"], p)
                        emit(
                            proof,
                            receipt(location, key, saved["records"]),
                            not verify and not proof.exists(),
                        )
                        print(
                            "verified",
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
    p.add_argument("--panels", choices=PANELS, nargs="+", required=True)
    p.add_argument("--steps", choices=STEPS, type=int, nargs="+", default=STEPS)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--seeds", choices=FITS, nargs="+", type=int, default=FITS)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
