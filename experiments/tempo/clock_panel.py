"""Independent confirmation on new starts of the early deadline switch."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, Body, Camera, generate, validate
from experiments.transfer.design import SEEDS
from experiments.transfer.records import HEADER, read, require, sha, write

from . import corner_panel, extension_panel, handover
from .extension_panel import controller, paired, relative
from .pacing import STEPS, episode, verify

FIRST, PAIRS = 706100868, 160
FOLDER = Path("benchmarks/tempo/clock")
TRACES = Path("results/tempo-clock")
TABLE, SPEC, LOCK = (FOLDER / name for name in ("cases.csv", "settings.json", "lock.json"))
ARMS = ("strict", "spin", "rare")
PRIMARY = ("rare", "spin", 30)
BUDGETS = (25, 30, 40)
BOOTSTRAP, DRAWS = 1049351040, 100000
EARLIER = (corner_panel, extension_panel, handover)


def existing(extra=()):
    known, used = corner_panel.prior()
    for panel in (*EARLIER, *extra):
        known.extend(read(panel.SPEC)["settings"])
        arr = np.loadtxt(panel.TABLE, skiprows=1, delimiter=",", dtype="<f4")
        used.update(row.tobytes() for row in arr[:, 2:].reshape(-1, 5))
    dev, pilot = generate(510946253, 16)
    known.extend(dev)
    used.update(row.tobytes() for row in pilot.reshape(-1, 5))
    return known, used


def fresh(first, count, extra=()):
    prior, seen = existing(extra)
    outlines = {Body(**i["body"]) for i in prior}
    cameras = {Camera(**i["camera"]) for i in prior}
    streams = {i["rng"] for i in prior}
    for seed in range(first, first + 1000):
        specs, rows = generate(seed, count)
        shapes = {Body(**i["body"]) for i in specs}
        views = {Camera(**i["camera"]) for i in specs}
        rng = {i["rng"] for i in specs}
        if len(shapes) != count or len(views) != count or len(rng) != count:
            continue
        if shapes & outlines or views & cameras or rng & streams:
            continue
        poses = {row.tobytes() for row in rows.reshape(-1, 5)}
        if len(poses) != 2 * count * COUNT or poses & seen:
            continue
        validate(specs, rows, count)
        return seed, specs, rows
    raise RuntimeError("No independent draw")


def save(seed, specs, rows, settings, table):
    write(settings, dict(seed=seed, settings=specs))
    with table.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for j, arr in enumerate(rows):
            for i, x in enumerate(arr):
                w.writerow([j, i, *[format(float(v), ".9g") for v in x.ravel()]])


def checked(seed, specs, rows, settings, table):
    require(read(settings) == dict(seed=seed, settings=specs), "Different settings")
    v = np.loadtxt(table, skiprows=1, delimiter=",", dtype="<f4")
    require(np.array_equal(v[:, :2], np.indices((len(specs), COUNT)).reshape(2, -1).T), "Order")
    require(np.array_equal(v[:, 2:], rows.reshape(-1, 10)), "Coordinates")
    return specs, rows


def design(weights=False):
    old = extension_panel.LOCK
    require(
        sha(old) == "aad1b65350ea5d17f401f16dbbdc6ae03e36b5b242b5bcba6a28a79f1f88ce07", "Parent"
    )
    parent = extension_panel.registration(weights)
    require(parent == read(old)["design"], "Parent dependencies")
    sources = [
        TABLE,
        SPEC,
        FOLDER / "protocol.md",
        old,
        extension_panel.ROOT / "summary.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("experiments/tempo/clock_report.py"),
        Path("experiments/tempo/statistics.py"),
        Path("experiments/tempo/handover.py"),
    ]
    for panel in EARLIER:
        sources.extend([panel.SPEC, panel.TABLE])
    return dict(
        files={**parent["files"], **{str(f): sha(f) for f in sources}},
        models=parent["models"],
        first=FIRST,
        seed=read(SPEC)["seed"],
        pairs=PAIRS,
        count=COUNT,
        fits=list(SEEDS),
        arms=list(ARMS),
        primary=list(PRIMARY),
        budgets=list(BUDGETS),
        commands=STEPS,
        bootstrap=BOOTSTRAP,
        draws=DRAWS,
    )


def check(weights=False):
    require(read(LOCK)["design"] == design(weights), "Changed registration")
    return checked(*fresh(FIRST, PAIRS), SPEC, TABLE)


@torch.no_grad()
def evaluate(directory, specs, rows, replay):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    for fit in SEEDS:
        for tag in ARMS:
            policy = None
            for j, (spec, cases) in enumerate(zip(specs, rows, strict=True)):
                file = directory / relative(tag, fit, j)
                body = Body(**spec["body"])
                sim = Simulator(body, COUNT, "cuda")
                if not file.exists():
                    require(not replay, "Missing trial")
                    if policy is None:
                        policy = controller(tag, fit)
                    eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                    trial = episode(policy, sim, eye, cases, spec["rng"])
                    file.parent.mkdir(exist_ok=True, parents=True)
                    with file.with_suffix(".part").open("xb") as f:
                        np.savez_compressed(f, **trial)
                    file.with_suffix(".part").replace(file)
                with np.load(file, allow_pickle=False) as z:
                    data = dict(z)
                verify(sim, cases, data)
                if tag != "strict":
                    with np.load(directory / relative("strict", fit, j), allow_pickle=False) as ref:
                        paired(ref, data, tag)
                if (j + 1) % 32 == 0:
                    print(fit, tag, j + 1, flush=True)
            del policy
        require(read(LOCK)["design"] == design(not replay), "Changed inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "register", "verify", "run", "replay"))
    parser.add_argument("--directory", type=Path, default=TRACES)
    a = parser.parse_args()
    if a.mode == "export":
        require(not LOCK.exists() and not TRACES.exists(), "Study started")
        FOLDER.mkdir(exist_ok=True, parents=True)
        seed, specs, rows = fresh(FIRST, PAIRS)
        save(seed, specs, rows, SPEC, TABLE)
        print(seed, len(specs), rows.shape)
    else:
        if a.mode == "register":
            require(not any(p.exists() for p in (a.directory, TRACES, LOCK)), "Study started")
            checked(*fresh(FIRST, PAIRS), SPEC, TABLE)
            write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design(True)))
        tasks = check(a.mode == "run")
        print("Registration", sha(LOCK), flush=True)
        if a.mode in ("run", "replay"):
            evaluate(a.directory, *tasks, a.mode == "replay")
