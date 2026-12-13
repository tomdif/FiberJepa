"""Add one frozen controller on the original short cases, in a separate ledger."""

import argparse
from pathlib import Path

import torch

from fiber.evaluate import save_result

from .challenge import BATCH, SIZES, SOURCE, draws
from .challenge import lock as original_lock
from .confirm import collect, scene, verify
from .sampling import EVALUATION
from .transcript import FITS, ROOT, check, counts, emit
from .transfer import filename, setup
from .transfer_lock import lock
from .transfer_methods import agent

OUT = ROOT / "transfer-short"


@torch.inference_mode()
def run(mode, panels, seeds, dest):
    original, first = original_lock()
    frozen, key = lock()
    check(frozen["original"] == original["inputs"], "Changed original study")
    setup()
    table = draws()
    for panel in panels:
        with scene(panel, table[panel]) as db:
            for seed in seeds:
                method = "unified"
                cfg = dict(
                    task=SOURCE[panel],
                    n=SIZES[panel],
                    panel=panel,
                    seed=seed,
                    variant=method,
                    budget=50,
                    offset=25,
                    history=False,
                    batch=BATCH,
                    smoke=False,
                    lock=key,
                    original_lock=first,
                    policy=frozen["policies"][str(seed)][method],
                )
                path = dest / filename(panel, seed, method)
                record = path.with_suffix(".verified.json")
                if not path.exists():
                    check(mode == "run" and not record.exists(), "Missing data")
                    a = agent(method, seed)
                    check(a.meta == cfg["policy"], "Controller changed")
                    rows = collect(a, db, db.rows, EVALUATION, BATCH)
                    del a
                    check(not path.exists(), "Simultaneous writers")
                    save_result(
                        path,
                        dict(
                            config=cfg, records=rows, summary=counts([r["first_hit"] for r in rows])
                        ),
                    )
                proof = verify(path, db, cfg)
                emit(record, proof, mode == "run" and not record.exists())
                check(lock()[1] == key and original_lock()[1] == first, "Registration changed")
                print(panel, seed, method, "replayed", len(db.rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "verify"))
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--panels", nargs="+", choices=SOURCE, default=tuple(SOURCE))
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
