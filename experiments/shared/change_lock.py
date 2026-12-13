"""Fix the two practice choices, the fresh draw and all paired comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from . import response_report, turn_lock, uncertainty_report
from .actuation import CONDITIONS, FOLDER
from .challenge import digest
from .change_cases import CASES, FEASIBLE, N, verify
from .change_methods import METHODS, make, metadata
from .transcript import FITS, ROOT, check, emit, read
from .transfer import PUSH, SEED
from .transfer_lock import lock as previous
from .transfer_methods import weights
from .turn_return import BATCH, BUDGET, GOAL

LOCK = FOLDER / "lock.json"
OUT = ROOT / "change"
TOTAL = 147456
REPS = 100000
RANDOM = 67028216
# A margin below zero asks whether a loss of that magnitude can be excluded.
TESTS = (
    *(
        (mode, f"adaptive{step}", f"pose{step}", 90, -2 if mode == "nominal" else 0)
        for step in (5, 10)
        for mode in CONDITIONS
    ),
    *(
        ("nominal", f"pose{step}", method, t, 0)
        for step, method in ((5, "wide"), (10, "visible10"))
        for t in (25, 90)
    ),
    ("nominal", "pose10", "late", 25, 0),
    ("nominal", "pose10", "late", 90, 0),
    ("nominal", "pose10", "rolling", 90, 0),
    ("nominal", "pose10", "pose5", 90, 0),
)
LEVEL = 1 - 0.05 / len(TESTS)


def filename(mode, k, s):
    return Path(mode) / str(s) / (k + ".json")


def choices():
    chosen = []
    for study in (uncertainty_report, response_report):
        z = read(study.SUMMARY)
        check(z == study.report(study.LEDGER.read_text()), "Practice decision")
        chosen.append(z["selected"])
    check(chosen[0] == "pose", "Pose study")
    return chosen


def design():
    _, origin = turn_lock.lock()
    prior, _ = previous()
    source = verify()
    selected = choices()
    correction = selected[1] if selected[1] != "original" else "joint"
    paths = [
        CASES,
        FEASIBLE,
        FOLDER / "cases.md",
        FOLDER / "protocol.md",
        FOLDER / "design.md",
        FOLDER / "practice-check.json",
        uncertainty_report.FOLDER / "design.md",
    ]
    for study in (uncertainty_report, response_report):
        paths += [study.LEDGER, study.SUMMARY]
    paths += [Path("fiber") / (k + ".py") for k in ("response", "uncertainty")]
    paths += [
        Path("experiments/shared") / (k + ".py")
        for k in (
            "actuation",
            "response",
            "response_report",
            "uncertainty",
            "uncertainty_report",
            "change_cases",
            "change_methods",
            "change_lock",
            "change_test",
            "change_report",
        )
    ]
    policies = {str(s): {k: metadata(prior, k, s, correction) for k in METHODS} for s in FITS}
    trials = [str(filename(mode, k, s)) for mode in CONDITIONS for k in METHODS for s in FITS]
    files = {str(weights("unified", s)) for s in FITS}
    check(len(trials) * N == TOTAL and len(TESTS) == 16, "Scope")
    return dict(
        origin=origin,
        inputs={str(p): digest(p) for p in paths},
        weights={p: prior["weights"][p] for p in sorted(files)},
        selected=selected,
        correction=correction,
        policies=policies,
        source=source,
        panel="fresh",
        seed=SEED[PUSH],
        offset=GOAL,
        history=False,
        n=N,
        batch=BATCH,
        budget=BUDGET,
        trials=trials,
        total=TOTAL,
        comparisons=[list(t) for t in TESTS],
        bootstrap=dict(seed=RANDOM, replicates=REPS, level=LEVEL),
    )


def config(data, key, mode, k, s):
    cfg = {
        q: data[q] for q in ("panel", "source", "offset", "history", "budget", "n", "seed", "batch")
    }
    return dict(**cfg, lock=key, mode=mode, variant=k, fit=s, policy=data["policies"][str(s)][k])


def register():
    import torch

    check(not LOCK.exists() and not OUT.exists(), "Register before evaluation")
    data = design()
    check(all(digest(p) == v for p, v in data["weights"].items()), "Weights")
    torch.set_num_threads(2)
    for s in FITS:
        for k in METHODS:
            who = make(k, s, data["correction"])
            check(who.meta == data["policies"][str(s)][k], "Policy")
            check(who.step == who.meta["commit"], "Feedback interval")
    emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=data), True)


def lock(weights=False):
    data = read(LOCK)["study"]
    check(data == design(), "Changed registration")
    if weights:
        check(all(digest(p) == v for p, v in data["weights"].items()), "Changed model")
    return data, digest(LOCK)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "verify", "weights"))
    arg = p.parse_args().mode
    if arg == "register":
        register()
    print(lock(arg == "weights")[1], TOTAL)
