"""Repeat all three development fits with the same version of the search code."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .challenge import digest
from .one_replay import PANELS, VARIANTS, rel, scenes, settings, tracker
from .transcript import DOCS, ROOT, check, counts, emit, read
from .transfer import receipt, setup

HOME = Path("one-current")
OUT = ROOT / HOME


def config(v, p, k, meta):
    task = p if p in PANELS[:4] else "pusht"
    cfg = dict(
        task=task,
        n=64 if p in PANELS[:4] else 256,
        budget=50,
        offset=25,
        history=False,
        variant=k,
        batch=8 if p in PANELS[:4] else 16,
        policy=meta,
        smoke=False,
    )
    if p == "practice":
        cfg.update(panel=p, input_sha256=digest(DOCS / "arrangements/practice.jsonl"))
    else:
        cfg.update(
            seed=588196 if p == "extension" else 42, init=72138714 if p == "extension" else 867254
        )
    cfg.update(
        fit=v,
        sources={
            str(f): digest(f)
            for f in (
                Path("fiber/shared/tracker.py"),
                Path("fiber/shared/passage.py"),
                Path("experiments/shared/settings.py"),
                Path("experiments/shared/one_refresh.py"),
                Path("experiments/shared/one_replay.py"),
                Path("experiments/shared/confirm.py"),
            )
        },
    )
    return cfg


@torch.inference_mode()
def run(variants, panels, dest, verify):
    from fiber.evaluate import save_result

    from .confirm import collect, replay
    from .extra import policy

    setup()
    for p in panels:
        with scenes(p) as (db, rows, seed):
            for v in variants:
                m = Path("models/shared") / (tracker(v) + ".pt")
                for k in settings(v, p):
                    f = dest / rel(v, p, k)
                    proof = f.with_suffix(".verified.json")
                    actor = policy(m, "cuda", k)
                    cfg = config(v, p, k, actor.meta)
                    check(cfg["n"] == len(rows) and cfg.get("seed", 0) == seed, "Simulator inputs")
                    if not f.exists():
                        check(not verify and not proof.exists(), "Missing data")
                        doc = collect(actor, db, rows, seed, cfg["batch"])
                        check(not f.exists(), "Trace collision")
                        save_result(
                            f,
                            dict(
                                config=cfg,
                                records=doc,
                                summary=counts([r["first_hit"] for r in doc]),
                            ),
                        )
                    obj = read(f)
                    check(obj["config"] == cfg, "Changed controls")
                    replay(db, rows, obj["records"], seed, cfg["batch"], True)
                    emit(
                        proof,
                        receipt(f, actor.meta["ckpt"], obj["records"]),
                        not verify and not proof.exists(),
                    )
                    print(v, p, k, "replayed", len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    cli.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
