"""Run one or more fixed conditions. Keep all grades sealed until full replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .actuation import CONDITIONS
from .challenge import digest
from .change_cases import Fresh, N
from .change_lock import LOCK, OUT, config, filename, lock
from .change_methods import METHODS, make
from .response import collect, replay
from .transcript import FITS, check, emit, read
from .transfer import receipt, setup
from .turn_return import BATCH, Arcs


@torch.inference_mode()
def run(action, seeds, methods, modes, dest, smoke_correction):
    from fiber.evaluate import save_result

    setup()
    pilot = action == "smoke"
    if pilot:
        db = Arcs("practice")
        db.rows = db.rows[:BATCH]
        correction = smoke_correction
    else:
        data, key = lock(action == "run")
        db = Fresh()
        check(db.digest == data["source"] and len(db.rows) == N, "Source")
        correction = data["correction"]
    for s in seeds:
        for k in methods:
            for mode in modes:
                if pilot:
                    actor = make(k, s, correction)
                    replay(db, collect(actor, db, mode), mode)
                    print(s, k, mode, "practice checked", len(db.rows), flush=True)
                    continue
                cfg = config(data, key, mode, k, s)
                path = dest / filename(mode, k, s)
                proof = path.with_suffix(".verified.json")
                if not path.exists():
                    check(action == "run" and not proof.exists(), "Trace missing")
                    actor = make(k, s, correction)
                    check(
                        actor.meta == cfg["policy"] and actor.step == actor.meta["commit"], "Policy"
                    )
                    records = collect(actor, db, mode)
                    check(not path.exists(), "Collision")
                    save_result(path, dict(config=cfg, records=records))
                    del actor, records
                doc = read(path)
                check(doc["config"] == cfg, "Provenance")
                replay(db, doc["records"], mode)
                emit(
                    proof,
                    receipt(path, key, doc["records"]),
                    action == "run" and not proof.exists(),
                )
                check(digest(LOCK) == key, "Registration changed")
                print(s, k, mode, "replayed", len(db.rows), flush=True)
    if not pilot:
        check(lock()[1] == key, "Inputs changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "run", "replay"))
    p.add_argument("--seeds", choices=FITS, type=int, nargs="+", default=FITS)
    p.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    p.add_argument("--modes", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--smoke-correction", default="joint")
    run(**vars(p.parse_args()))
