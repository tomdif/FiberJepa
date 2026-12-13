"""Run the joint fit on the exact Combined regression grid with native replays."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

from fiber import adaptation, unified_v2
from fiber.registration import Registered

from . import combined_repeat as shared
from . import transfer, v2_fit
from .challenge import digest
from .ticks import FinalLook, calls
from .transcript import FITS, ROOT, TASKS, check, emit, read, sha

OUT = ROOT / "v2-regression"


@lru_cache
def signature():
    files = [
        v2_fit.HOME / "regression.md",
        v2_fit.MANIFEST,
        Path("experiments/shared/v2_repeat.py"),
        Path("experiments/shared/v2_repeat_report.py"),
        Path("experiments/shared/combined_replay_report.py"),
    ]
    return sha((shared.signature() + "".join(digest(p) for p in files)).encode())


@lru_cache
def weights():
    return v2_fit.audit()["weights"]


def config(b, s):
    f = str(v2_fit.path(s))
    return dict(
        **asdict(b),
        fit=s,
        history=b.panel == "official",
        sources=signature(),
        fork="hjepa" if b.fork else "ordinary",
        path=f,
        fit_record=weights()[f],
        device="cuda",
        commit=5 if b.clock == "final" else b.step,
        extra_clock=calls(b.budget) if b.clock == "final" else None,
    )


def last_look(who, budget):
    """Carry the shared image map and response memory into the last five moves."""
    calibrated = who.policy
    step = calibrated.policy.actor
    method = who.meta["v2_spec"]["estimator"]
    inner = Registered(adaptation.wrap(step, method))
    check(inner.step == 5 and who.step == 10, "Incompatible clocks")
    bridge = SimpleNamespace(actor=inner, meta=who.meta, recurrent=who.recurrent)
    return FinalLook(bridge, budget)


def agent(b, s, cfg):
    check(digest(Path(cfg["path"])) == cfg["fit_record"]["ckpt"], "Checkpoint")
    who = unified_v2.controller(cfg["path"], cfg["device"], interval=b.step)
    check(who.meta["v2_spec"] == cfg["fit_record"]["spec"] and who.meta["seed"] == s, "Recipe")
    if b.clock == "final":
        who = last_look(who, b.budget)
        check(who.meta["decisions_after"] == cfg["extra_clock"], "Observation times")
    check(who.step == cfg["commit"], "Commit")
    return who


@torch.inference_mode()
def run(panels, tasks, seeds, clocks, dest, verify):
    from fiber.evaluate import save_result

    transfer.setup()
    scope = [
        b for b in shared.blocks() if b.panel in panels and b.task in tasks and b.clock in clocks
    ]
    check(len({b.fork for b in scope}) == 1, "Choose a single simulator fork per process")
    for b in scope:
        with shared.scene(b) as db:
            check(len(db.rows) == b.n, "Case count")
            for s in seeds:
                cfg = config(b, s)
                file = dest / b.filename(s)
                proof = file.with_suffix(".verified.json")
                if not file.exists():
                    check(not verify and not proof.exists(), "Missing tape")
                    model = agent(b, s, cfg)
                    rows = shared.collect(b, db, model, cfg)
                    del model
                    check(not file.exists(), "Output collision")
                    save_result(file, dict(config=cfg, records=rows))
                obj = read(file)
                check(obj["config"] == cfg and len(obj["records"]) == b.n, "Trace identities")
                shared.replay(b, db, obj["records"])
                emit(
                    proof,
                    transfer.receipt(file, signature(), obj["records"]),
                    not verify and not proof.exists(),
                )
                print("replayed", b.filename(s), b.n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=shared.PANEL, required=True)
    p.add_argument("--tasks", nargs="+", choices=(*TASKS, "fourroom"), default=(*TASKS, "fourroom"))
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--clocks", nargs="+", choices=shared.SCHEDULE, default=shared.SCHEDULE)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    shared.grid()
    run(**vars(p.parse_args()))
