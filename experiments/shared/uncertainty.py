"""Practice only. Compare alternatives for spending the last 128 forecasts."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from fiber.uncertainty import TRIALS, build

from .interval import collect
from .placement import PANELS
from .transcript import FITS, ROOT, check, emit, read
from .transfer import PUSH, Endpoints, receipt, replay, setup
from .transfer_methods import weights
from .turn_return import Arcs

OUT = ROOT / "uncertainty"
MODES = (5, 10)


def config(step, k, p, s, source, policy):
    return dict(
        variant=k,
        panel=p,
        source=source,
        seed=585681513,
        fit=s,
        policy=policy,
        budget=90,
        batch=16,
        commit=step,
        offset=75,
        history=False,
        lock="development",
    )


@torch.inference_mode()
def run(methods, seeds, steps, panels, device, dest, verify):
    from fiber.evaluate import save_result

    setup()
    for p in panels:
        db = Endpoints(PUSH, True) if p == "archived" else Arcs("practice")
        for step in steps:
            for s in seeds:
                for k in methods:
                    start = time.monotonic()
                    actor = build(weights("unified", s), device, step, k)
                    check(actor.step == step and actor.meta["forecasts"] == 641, "Cost")
                    cfg = config(step, k, p, s, db.digest, actor.meta)
                    path = dest / p / str(step) / str(s) / (k + ".json")
                    proof = path.with_suffix(".verified.json")
                    if not path.exists():
                        check(not verify and not proof.exists(), "Missing actions")
                        rows = collect(actor, db, 90)
                        check(not path.exists(), "Collision")
                        save_result(path, dict(config=cfg, records=rows))
                    doc = read(path)
                    check(doc["config"] == cfg, "Configuration")
                    rows = doc["records"]
                    replay(db, rows, len(db.rows))
                    emit(
                        proof, receipt(path, "development", rows), not verify and not proof.exists()
                    )
                    print(
                        p,
                        step,
                        s,
                        k,
                        "replayed",
                        len(rows),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    p.add_argument("--steps", type=int, choices=MODES, nargs="+", default=MODES)
    p.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    p.add_argument("--methods", choices=TRIALS, nargs="+", default=tuple(TRIALS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
