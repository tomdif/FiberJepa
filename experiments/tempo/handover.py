"""Test one intervention versus multiple attempts on a new corner panel."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body, Camera, validate
from experiments.transfer.design import BODIES, CAMERAS, SEEDS
from experiments.transfer.records import HEADER, read, require, sha, write

from . import corner_panel, corner_trial, extension_panel, reclaim, rescue
from .corner_set import CAPS, END, suite

FIRST = 310987784
PAIRS = 128
SEED = 693871475
DRAWS = 100000
ARMS = ("clear", "origin", "lever", "fast", "mix", "once", "sixteen", "strict")
COMPARISONS = (
    ("once", "mix"),
    ("once", "clear"),
    ("origin", "clear"),
    ("fast", "lever"),
    ("fast", "origin"),
    ("lever", "clear"),
    ("mix", "lever"),
    ("once", "fast"),
    ("strict", "sixteen"),
    ("strict", "once"),
)
PRIMARY = (*COMPARISONS[0], END)
FOLDER = corner_panel.FOLDER / "handover"
LOCK = FOLDER / "lock.json"
TABLE = FOLDER / "cases.csv"
SPEC = FOLDER / "settings.json"
TRACES = Path("results/tempo-handover")
TRACK = ("clear", "origin"), ("lever", "fast"), ("mix", "once")


def draw():
    known, used = corner_panel.prior()
    for specs, rows in (corner_panel.checked(), extension_panel.checked()):
        known.extend(specs)
        used.update(row.tobytes() for row in rows.reshape(-1, 5))
    bodies = set(BODIES.values()) | {Body(**s["body"]) for s in known}
    cameras = set(CAMERAS.values()) | {Camera(**s["camera"]) for s in known}
    past = {s["rng"] for s in known}
    for seed in range(FIRST, FIRST + 1000):
        specs, rows = suite(seed, PAIRS, bodies)
        unique = {v.tobytes() for v in rows.reshape(-1, 5)}
        views = {Camera(**s["camera"]) for s in specs}
        rng = {s["rng"] for s in specs}
        if len(unique) != 2 * PAIRS * COUNT or (unique & used):
            continue
        if len(views) != PAIRS or views & cameras or rng & past or len(rng) != PAIRS:
            continue
        require(not bodies.intersection(Body(**s["body"]) for s in specs), "Old outline")
        validate(specs, rows, PAIRS)
        return seed, specs, rows
    raise ValueError("No new schedule")


def export():
    require(not any(p.exists() for p in (LOCK, TABLE, SPEC, TRACES)), "Existing experiment")
    seed, specs, rows = draw()
    write(SPEC, dict(seed=seed, settings=specs))
    with TABLE.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for j, arr in enumerate(rows):
            for i, x in enumerate(arr):
                w.writerow([j, i, *[format(float(v), ".9g") for v in x.ravel()]])
    print(seed, PAIRS * COUNT, len(ARMS) * len(SEEDS) * PAIRS * COUNT)


def checked():
    seed, specs, rows = draw()
    require(read(SPEC) == dict(seed=seed, settings=specs), "Schedule changed")
    v = np.loadtxt(TABLE, skiprows=1, delimiter=",", dtype="<f4")
    require(np.array_equal(v[:, :2], np.indices((PAIRS, COUNT)).reshape(2, -1).T), "Order or count")
    require(np.array_equal(v[:, 2:], rows.reshape(-1, 10)), "Coordinates")
    return specs, rows


def design(weights=False):
    old = extension_panel.LOCK
    require(
        sha(old) == "aad1b65350ea5d17f401f16dbbdc6ae03e36b5b242b5bcba6a28a79f1f88ce07", "Parent"
    )
    inherited = extension_panel.registration(weights)
    require(inherited == read(old)["design"], "Locked dependencies")
    sources = [
        Path("experiments/tempo") / f"{k}.py"
        for k in (
            "handover",
            "handover_report",
            "statistics",
            "reclaim",
            "rescue",
            "rescue_report",
            "gap_probe",
            "gap_report",
        )
    ]
    sources.extend(
        [
            TABLE,
            SPEC,
            old,
            FOLDER / "protocol.md",
            corner_panel.FOLDER / "rescue/summary.json",
            corner_panel.FOLDER / "rescue/phases/summary.json",
        ]
    )
    return dict(
        files={**inherited["files"], **{str(path): sha(path) for path in sources}},
        models=inherited["models"],
        first_seed=FIRST,
        seed=read(SPEC)["seed"],
        pairs=PAIRS,
        starts=COUNT,
        fits=list(SEEDS),
        arms=list(ARMS),
        commands=END,
        primary=list(PRIMARY),
        contrasts=[list(c) for c in COMPARISONS],
        budgets=list(CAPS),
        resamples=DRAWS,
        bootstrap=SEED,
    )


def verify(weights=False):
    require(design(weights) == read(LOCK)["design"], "Changed study")
    return checked()


def make(tag, fit):
    require(tag in ARMS and fit in SEEDS, "Policy")
    if tag in ("clear", "sixteen"):
        return corner_trial.policy_factory(tag, fit)
    if tag in ("mix", "lever"):
        return rescue.make(tag, fit)
    return reclaim.make(tag, fit)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("export", "register", "verify", "run", "replay"))
    cli.add_argument("--directory", type=Path, default=TRACES)
    args = cli.parse_args()
    if args.mode == "export":
        export()
        return
    if args.mode == "register":
        require(not any(p.exists() for p in (args.directory, TRACES, LOCK)), "Study started")
        checked()
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design(True)))
    specs, rows = verify(args.mode == "run")
    print("Verified", sha(LOCK), flush=True)
    if args.mode in ("run", "replay"):
        for fit in SEEDS:
            print("Begin", fit, flush=True)
            corner_trial.evaluate(
                ARMS, args.directory, fit, specs, rows, args.mode == "replay", make
            )
            require(design(True) == read(LOCK)["design"], "Changed inputs during experiment")
            print("Complete", fit, flush=True)


if __name__ == "__main__":
    main()
