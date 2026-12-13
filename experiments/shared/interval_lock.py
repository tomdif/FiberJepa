"""Bind the practice decision, both panel sources, all checkpoint hashes and the grade."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from scripts.get_hjepa import FILES

from . import deadline_lock as earlier
from .challenge import digest
from .choose_interval import DECISION, FOLDER, LEDGER, compare, metadata
from .horizon_report import TASKS
from .interval import make
from .transcript import FITS, ROOT, check, emit, read
from .transfer import PUSH, ROOM, STEPS
from .transfer_lock import lock as base_lock
from .windows import SIZES

OUT = ROOT / "interval-test"
LOCK = FOLDER / "lock.json"
ARMS = ("selected", "other", "held_frame", "regular")
PUBLIC = ARMS[:2]
TOTAL = 20280
REGRESSION = 900
REPS = 100000
RANDOM = 98276045
TESTS = ((PUSH, "held_frame", 0), (PUSH, "regular", -3), (ROOM, "regular", -1), (PUSH, "other", 0))


def names(panel):
    check(panel in SIZES or panel in TASKS, "Unknown panel")
    return ARMS if panel in SIZES else PUBLIC


def grid(public=False):
    return [(p, s, k) for p in (TASKS if public else SIZES) for s in FITS for k in names(p)]


def relative(p, s, k):
    return Path(p) / str(s) / (k + ".json")


def core():
    prior, key = earlier.lock()
    data, original = base_lock()
    check(prior["original"] == original, "Earlier experiment")
    choice = read(DECISION)
    check(choice == compare(LEDGER.read_text()), "Decision")
    methods = {k: choice.get(k, k) for k in ARMS}
    files = [
        FOLDER / "protocol.md",
        LEDGER,
        DECISION,
        Path("fiber/interval.py"),
        Path("scripts/get_hjepa.py"),
        Path("fiber/hbench.py"),
    ]
    files.extend(
        Path("experiments/shared") / (k + ".py")
        for k in (
            "unified_public",
            "horizon_report",
            "interval",
            "choose_interval",
            "interval_lock",
            "interval_test",
            "interval_report",
        )
    )
    panels = {}
    for p in SIZES:
        panels[p] = {**prior["panels"][p], "budget": STEPS[p]}
        del panels[p]["commit"]
    for p, (offset, budget) in TASKS.items():
        panels[p] = dict(
            panel=p,
            task=p,
            source=FILES[p][1],
            offset=offset,
            budget=budget,
            batch=10,
            seed=42,
            history=False,
        )
    check(
        sum(SIZES[p] for p, _, _ in grid()) == TOTAL and len(grid(True)) * 50 == REGRESSION,
        "Counts",
    )
    return dict(
        source=key,
        weights=prior["weights"],
        files={str(f): digest(f) for f in files},
        methods=methods,
        panels=panels,
        policies={
            str(s): {k: metadata(data["policies"][str(s)], v) for k, v in methods.items()}
            for s in FITS
        },
        tests=list(map(list, TESTS)),
        replicates=REPS,
        seed=RANDOM,
        total=TOTAL,
        public=REGRESSION,
        traces=[str(relative(*r)) for r in grid() + grid(True)],
    )


def config(data, key, p, s, k):
    check(k in names(p), "Wrong arm")
    policy = data["policies"][str(s)][k]
    return dict(
        **data["panels"][p],
        policy=policy,
        variant=k,
        method=data["methods"][k],
        commit=policy["commit"],
        lock=key,
    )


def register():
    check(not OUT.exists() and not LOCK.exists(), "Lock before evaluation")
    data = core()
    torch.set_num_threads(2)
    for s in FITS:
        for k, method in data["methods"].items():
            who = make(method, s, "cpu")
            cfg = data["policies"][str(s)][k]
            check({**who.meta, "device": "cuda"} == cfg, "Checkpoint or policy")
            check(
                who.step == (5 if k == "regular" else 10) and cfg["forecasts"] == 641,
                "Clock or candidate count",
            )
    emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=data), True)


def lock(weights=False):
    data = read(LOCK)["study"]
    check(data == core(), "Sparse-feedback registration drift")
    if weights:
        check(all(digest(p) == d for p, d in data["weights"].items()), "Wrong checkpoints")
    return data, digest(LOCK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "register", "weights"))
    mode = parser.parse_args().mode
    if mode == "register":
        register()
    print("Registration", lock(mode == "weights")[1])
