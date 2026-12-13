"""Repeat constructed image pairs at the published Direct action interval."""

from __future__ import annotations

import argparse
from pathlib import Path

from .challenge import BATCH, FITS, digest, draws, lock, raw_config
from .sampling import DIR, EVALUATION
from .transcript import ROOT, check, counts, emit, read

PANEL = "generated"
OUT = ROOT / "short-direct"


def settings(study, key, s):
    cfg = raw_config(study, key, PANEL, s, "e5")
    model = dict(cfg["policy"], commit=25)
    check(model.pop("horizons") == [5, 4, 3, 2, 1] * 2, "Previous schedule")
    return dict(cfg, policy=model, program=digest(__file__), design=digest(DIR / "direct.md"))


def run(mode, dest):
    import torch

    from fiber.data import Archive
    from fiber.evaluate import save_result, solve_batch

    from .confirm import pool, scene, verify
    from .peer import CACHE, Peer, pinned, runtime
    from .practice import initialize

    initialize()
    data, key = lock()
    actors = pinned()["training_seeds"]
    runtime()
    with torch.inference_mode(), scene(PANEL, draws()[PANEL]) as db:
        for s in FITS:
            cfg = settings(data, key, s)
            path = dest / f"{s}.json"
            proof = path.with_suffix(".verified.json")
            if not path.exists():
                check(mode == "run" and not proof.exists(), "Missing output")
                item = next(a for a in actors if a["seed"] == s)
                with Archive("pusht") as archive:
                    actor = Peer(item, "pusht", archive, "cuda", CACHE)
                check(actor.meta == cfg["policy"] and actor.step == 25, "Direct policy")
                rows = []
                with pool("pusht", BATCH) as envs:
                    for i in range(0, len(db.rows), BATCH):
                        batch, _ = solve_batch(
                            actor,
                            db,
                            db.rows[i : i + BATCH],
                            EVALUATION + i,
                            commit=actor.step,
                            history=False,
                            save_actions=True,
                            pool=envs,
                        )
                        rows.extend(batch)
                save_result(
                    path,
                    dict(config=cfg, records=rows, summary=counts([r["first_hit"] for r in rows])),
                )
                del actor
            info = verify(path, db, cfg)
            emit(proof, info, mode == "run" and not proof.exists())
            check(read(proof)["file"] == digest(path) and lock()[1] == key, "Record")
            print(s, len(db.rows), "replayed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--dest", type=Path, default=OUT)
    run(**vars(parser.parse_args()))
