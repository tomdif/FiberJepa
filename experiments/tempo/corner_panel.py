"""Independent corner stress panel. Separate distribution and time limit."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body, Camera, validate
from experiments.transfer.design import BODIES, CAMERAS, SEEDS
from experiments.transfer.records import HEADER, read, require, sha, write

from .corner_set import CAPS, END, PILOT, suite
from .design import LOCK as PARENT
from .design import ROOT as TEMPO
from .design import history, load

FIRST = 51175291
PAIRS = 64
SEED = 8710653
DRAWS = 50000
ARMS = ("renew", "early", "clear", "ratchet", "sixteen")
PRIMARY = ("clear", "early")
FOLDER = TEMPO / "corners"
TABLE = FOLDER / "cases.csv"
SPEC = FOLDER / "settings.json"
LOCK = FOLDER / "lock.json"
TRACES = Path("results/tempo-corners")
SOURCES = [
    Path("fiber/tempo/sweep.py"),
    *(Path("fiber/pro") / f"{s}.py" for s in ("__init__", "model", "optics", "policy", "search")),
    *(
        Path("experiments/tempo") / f"{s}.py"
        for s in (
            "corner_set",
            "corner_trial",
            "pivot",
            "corner_panel",
            "corner_report",
            "pacing",
            "development",
        )
    ),
    Path("experiments/tempo/portfolio.json"),
    Path("experiments/transfer/records.py"),
    FOLDER / "protocol.md",
    SPEC,
    TABLE,
]


def prior():
    known, poses = history()
    for settings, tasks in (load(), suite()):
        known.extend(settings)
        poses.update(v.tobytes() for v in tasks.reshape(-1, 5))
    return known, poses


def draw():
    known, used = prior()
    bodies = set(BODIES.values()) | {Body(**s["body"]) for s in known}
    cameras = set(CAMERAS.values()) | {Camera(**s["camera"]) for s in known}
    past = {s["rng"] for s in known}
    for seed in range(FIRST, FIRST + 1000):
        specs, values = suite(seed, PAIRS, bodies)
        views = {Camera(**s["camera"]) for s in specs}
        new = {s["rng"] for s in specs}
        poses = {row.tobytes() for row in values.reshape(-1, 5)}
        if len(views) != PAIRS or len(new) != PAIRS or len(poses) != PAIRS * COUNT * 2:
            continue
        if views & cameras or new & past or poses & used:
            continue
        validate(specs, values, PAIRS)
        require(not bodies.intersection(Body(**s["body"]) for s in specs), "Old shape")
        return seed, specs, values
    raise RuntimeError("No independent draw")


def export():
    require(not TRACES.exists() and not LOCK.exists(), "Use a new study")
    seed, specs, values = draw()
    write(SPEC, dict(seed=seed, settings=specs))
    with TABLE.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["pair", *HEADER.split(",")])
        for j, tasks in enumerate(values):
            for k, task in enumerate(tasks):
                writer.writerow([j, k, *[format(float(x), ".9g") for x in task.ravel()]])


def checked():
    seed, specs, tasks = draw()
    require(read(SPEC) == dict(seed=seed, settings=specs), "Changed settings")
    values = np.loadtxt(TABLE, skiprows=1, delimiter=",", dtype=np.float32)
    require(values.shape == (PAIRS * COUNT, 12), "Trial table shape")
    require(
        np.array_equal(values[:, :2], np.indices((PAIRS, COUNT)).reshape(2, -1).T), "Task index"
    )
    require(np.array_equal(values[:, 2:], tasks.reshape(-1, 10)), "Tasks changed")
    return specs, tasks


def registration(weights=False):
    require(
        sha(PARENT) == "7ee4e2642925a766b4216f32486e3faa7738619a4e3035649592d4498fc14982", "Parent"
    )
    files = {str(p): sha(p) for p in SOURCES}
    for name in ("transfer", "replication", "contour", "tempo"):
        p = Path("benchmarks") / name / "lock.json"
        files[str(p)] = sha(p)
        for file, h in read(p)["files"].items():
            require(sha(file) == h, file)
            files[file] = h
    models = read(PARENT)["models"]
    keep = {
        f"models/{k}_{seed}.pt"
        for seed in SEEDS
        for k in ("aimed", "school/tempo_inverse", "school/tempo_time")
    }
    expected = {k: models[k]["sha256"] for k in sorted(keep)}
    if weights:
        for k, h in expected.items():
            require(sha(k) == h, k)
    return dict(
        parent=sha(PARENT),
        pilot=PILOT,
        first_draw=FIRST,
        draw=read(SPEC)["seed"],
        pairs=PAIRS,
        starts=COUNT,
        arms=list(ARMS),
        fits=list(SEEDS),
        commands=END,
        checkpoints=list(CAPS),
        primary=list(PRIMARY),
        resamples=DRAWS,
        bootstrap=SEED,
        files=files,
        models=expected,
    )


def verify(weights=False):
    require(read(LOCK)["design"] == registration(weights), "Changed corner protocol")
    return checked()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("export", "register", "verify", "run", "replay"))
    cli.add_argument("--directory", type=Path, default=TRACES)
    args = cli.parse_args()
    if args.task == "export":
        export()
        return
    if args.task == "register":
        require(not args.directory.exists() and not TRACES.exists(), "Results already present")
        checked()
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=registration(True)))
    specs, cases = verify(args.task == "run")
    print("Checked", sha(LOCK), flush=True)
    if args.task in ("run", "replay"):
        from .corner_trial import evaluate

        for seed in SEEDS:
            print("Fit", seed, flush=True)
            evaluate(ARMS, args.directory, seed, specs, cases, args.task == "replay")


if __name__ == "__main__":
    main()
