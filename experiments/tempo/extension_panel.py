"""Reserve previously unused shape and camera pairs to test timing and braking."""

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
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from . import backup, brake, corner_panel, grace
from .design import ROOT as TEMPO
from .pacing import STEPS, episode, verify

PAIRS = 128
DRAW = 93518337
BOOTSTRAP = 74062439
RESAMPLES = 100000
ARMS = ("strict", "recovery", "grace", "spin", "rare", "check")
PRIMARY = ("spin", "grace", 30)
COMPARISONS = (
    ("spin", "grace"),
    ("spin", "recovery"),
    ("spin", "strict"),
    ("rare", "spin"),
    ("check", "spin"),
    ("rare", "strict"),
    ("check", "strict"),
)
BUDGETS = (25, 30, 40)
ROOT = TEMPO / "extensions"
TABLE = ROOT / "cases.csv"
SPEC = ROOT / "settings.json"
LOCK = ROOT / "lock.json"
TRACES = Path("results/tempo-extensions")
SOURCES = (
    "extension_panel",
    "extension_report",
    "pacing",
    "fallback",
    "grace",
    "brake",
    "backup",
    "pace_report",
)


def draw():
    known, used = corner_panel.prior()
    others, values = corner_panel.checked()
    known.extend(others)
    used.update(q.tobytes() for q in values.reshape(-1, 5))
    for seed in range(DRAW, DRAW + 1000):
        spec, rows = generate(seed, PAIRS)
        if any(
            {cls(**r[name]) for r in spec}.intersection(cls(**s[name]) for s in known)
            for name, cls in (("body", Body), ("camera", Camera))
        ):
            continue
        if {r["rng"] for r in spec}.intersection(r["rng"] for r in known):
            continue
        poses = {q.tobytes() for q in rows.reshape(-1, 5)}
        if len(poses) != PAIRS * COUNT * 2 or poses & used:
            continue
        validate(spec, rows, PAIRS)
        return seed, spec, rows
    raise RuntimeError("No clean draw")


def export():
    require(not LOCK.exists() and not TRACES.exists(), "Use a new study")
    seed, specs, rows = draw()
    ROOT.mkdir(exist_ok=True, parents=True)
    write(SPEC, dict(seed=seed, settings=specs))
    with TABLE.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for j, tasks in enumerate(rows):
            for i, v in enumerate(tasks):
                w.writerow([j, i, *[format(float(x), ".9g") for x in v.ravel()]])
    print(seed, PAIRS, COUNT, len(ARMS) * PAIRS * COUNT * len(SEEDS))


def checked():
    seed, specs, rows = draw()
    require(read(SPEC) == dict(seed=seed, settings=specs), "New settings")
    contents = np.loadtxt(TABLE, skiprows=1, delimiter=",", dtype=np.float32)
    require(np.array_equal(contents[:, :2], np.indices((PAIRS, COUNT)).reshape(2, -1).T), "Order")
    require(np.array_equal(contents[:, 2:], rows.reshape(-1, 10)), "Tasks")
    return specs, rows


def registration(weights=False):
    plan = read(corner_panel.LOCK)["design"]
    require(plan == corner_panel.registration(weights), "Prior registration")
    sources = [Path("experiments/tempo") / (tag + ".py") for tag in SOURCES]
    sources.extend([TABLE, SPEC, ROOT / "protocol.md", corner_panel.LOCK])
    files = {**plan["files"], **{str(path): sha(path) for path in sources}}
    return dict(
        files=files,
        models=plan["models"],
        first_draw=DRAW,
        draw=read(SPEC)["seed"],
        pairs=PAIRS,
        starts=COUNT,
        arms=list(ARMS),
        fits=list(SEEDS),
        commands=STEPS,
        primary=list(PRIMARY),
        comparisons=[list(z) for z in COMPARISONS],
        budgets=list(BUDGETS),
        bootstrap=BOOTSTRAP,
        resamples=RESAMPLES,
    )


def check(weights=False):
    require(read(LOCK)["design"] == registration(weights), "Changed protocol or inputs")
    return checked()


def controller(tag, fit):
    if tag in ("strict", "recovery"):
        base = TempoPolicy(COUNT, "cuda", seed=fit, rectify=False)
        return Extend(base, prefix=25 if tag == "strict" else 16, corner=tag == "recovery")
    if tag == "grace":
        return grace.make("five", fit)
    if tag == "spin":
        return brake.make("spin", fit)
    if tag in ("rare", "check"):
        return backup.make(tag, fit)
    raise ValueError(tag)


def relative(tag, fit, j):
    return Path(f"{tag}_s{fit}") / f"trial{j:03d}.npz"


def paired(ref, data, tag):
    for k in ("goal", "geometry", "matrix", "estimated"):
        require(np.array_equal(ref[k], data[k]), "Different " + k)
    require(np.array_equal(ref["observation"][:, 0], data["observation"][:, 0]), "Start")
    if tag in ("recovery", "grace", "spin"):
        require(np.array_equal(ref["actions"][:, :16], data["actions"][:, :16]), "Early commands")


@torch.no_grad()
def evaluate(directory, specs, values, replay):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    for fit in SEEDS:
        for tag in ARMS:
            model = None
            for j, (spec, cases) in enumerate(zip(specs, values, strict=True)):
                path = directory / relative(tag, fit, j)
                body = Body(**spec["body"])
                sim = Simulator(body, COUNT, "cuda")
                if not path.exists():
                    require(not replay, "Missing result")
                    if model is None:
                        model = controller(tag, fit)
                    eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                    result = episode(model, sim, eye, cases, spec["rng"])
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.with_suffix(".part").open("xb") as f:
                        np.savez_compressed(f, **result)
                    path.with_suffix(".part").replace(path)
                with np.load(path, allow_pickle=False) as f:
                    data = dict(f)
                verify(sim, cases, data)
                if tag != "strict":
                    with np.load(directory / relative("strict", fit, j), allow_pickle=False) as z:
                        paired(z, data, tag)
                if (j + 1) % 16 == 0:
                    print(fit, tag, j + 1, flush=True)
            del model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("export", "register", "verify", "run", "replay"))
    cli.add_argument("--directory", type=Path, default=TRACES)
    args = cli.parse_args()
    if args.action == "export":
        export()
        return
    if args.action == "register":
        require(not TRACES.exists() and not args.directory.exists(), "Results present")
        checked()
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=registration(True)))
    specs, rows = check(args.action == "run")
    print("Registration", sha(LOCK), flush=True)
    if args.action in ("run", "replay"):
        evaluate(args.directory, specs, rows, args.action == "replay")


if __name__ == "__main__":
    main()
