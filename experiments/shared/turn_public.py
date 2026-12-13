"""Descriptive regression using the exact reference decision times on public starts."""

import argparse
from pathlib import Path

import torch

from .challenge import digest
from .horizon_report import TASKS
from .interval_lock import lock as interval_lock
from .interval_lock import relative
from .interval_test import public
from .transcript import FITS, ROOT, check, emit, read
from .transfer import receipt, setup
from .transfer_lock import lock
from .turn_methods import PUBLIC, make, metadata

OUT = ROOT / "turn-public"


def config(frozen, key, data, p, s, k):
    settings = frozen["panels"][p]
    return dict(
        **settings,
        variant=k,
        lock=key,
        policy=metadata(data, k, s, settings["budget"]),
        code={
            name: digest(name)
            for name in (
                "experiments/shared/turn_methods.py",
                "experiments/shared/ticks.py",
                "experiments/shared/turn_public.py",
                "fiber/placement.py",
                "fiber/spans.py",
            )
        },
    )


@torch.inference_mode()
def run(tasks, seeds, methods, dest, verify):
    from fiber.evaluate import save_result

    from .horizon import Images, replay

    setup()
    frozen, key = interval_lock(True)
    data, _ = lock()
    for p in tasks:
        db = Images(p)
        for s in seeds:
            for k in methods:
                path = dest / relative(p, s, k)
                cfg = config(frozen, key, data, p, s, k)
                proof = path.with_suffix(".verified.json")
                if not path.exists():
                    check(not verify and not proof.exists(), "Missing trace")
                    who = make(k, s, "cuda", cfg["budget"])
                    check(who.meta == cfg["policy"], "Specification")
                    rows = public(who, db, cfg)
                    check(not path.exists(), "Collision")
                    save_result(path, dict(config=cfg, records=rows))
                doc = read(path)
                check(doc["config"] == cfg, "Policy inputs")
                replay(db, doc["records"])
                emit(proof, receipt(path, key, doc["records"]), not verify and not proof.exists())
                print(p, s, k, "replayed", len(doc["records"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=tuple(TASKS))
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    cli.add_argument("--methods", nargs="+", choices=PUBLIC, default=PUBLIC)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
