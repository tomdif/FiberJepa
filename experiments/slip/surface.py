"""Reserve new starts and vary only contact friction within a trio of scenes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT
from experiments.tempo import clock_panel as clock
from experiments.tempo.pacing import episode, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import read, require, sha, write

from .collect import FRICTION
from .controller import make
from .data import LEARN, OUT, TEACHER
from .model import MODES
from .pilot import LEVELS, STEPS
from .pilot_report import inspect

FIRST = 861736593
GROUPS = 128
CONTACT = 584970043
BOOTSTRAP = 905310549
DRAWS = 100000
SEEDS = (0, 42, 3072)
ARMS = tuple(MODES)
LEVEL = ("nominal", "lower", "higher")
PRIMARY = (("visual", "static"), ("shear", "visual"), ("shear", "pressure"), ("shear", "motion"))
EXTRA = (
    ("static", "tempo"),
    ("visual", "tempo"),
    ("pressure", "visual"),
    ("shear", "tempo"),
    ("label", "shear"),
    ("label", "visual"),
)
DOC = Path("benchmarks/slip/transfer")
LOCK = DOC / "lock.json"
SPEC = DOC / "settings.json"
TABLE = DOC / "cases.csv"
COEFFICIENTS = DOC / "grip.json"
TRACES = Path("results/slip/transfer")
REPEATS = Path("models/slip-repeats")
OLD = Path("benchmarks/artifacts")
BUNDLES = ("slip-fits", "slip-repeats")


def coefficients(n=GROUPS):
    """Uniform random draw in each of two friction intervals per outline."""
    rng = np.random.Generator(np.random.PCG64(CONTACT))
    values = []
    excluded = {np.float32(v) for v in (*FRICTION, *LEVELS)}
    for _ in range(n):
        row = [0.3]
        for low, high in ((0.04, 0.24), (0.40, 0.95)):
            while True:
                v = np.float32(rng.uniform(low, high))
                if v not in excluded:
                    break
            excluded.add(v)
            row.append(float(v))
        values.append(row)
    return values


def draw():
    return clock.fresh(FIRST, GROUPS, (clock,))


def tables():
    specs, tasks = clock.checked(*draw(), SPEC, TABLE)
    mu = coefficients()
    require(mu == read(COEFFICIENTS), "Different coefficient pairs")
    return specs, tasks, mu


def weights_for(tag, seed):
    return (OUT if seed == 0 else REPEATS) / f"{tag}_{seed}.pt"


def validate_training(weights=False):
    known = {}
    for label in BUNDLES:
        known.update(read(OLD / f"{label}.json")["files"])
    checks = {}
    for seed in SEEDS:
        schedule = None
        for tag in ARMS:
            p = weights_for(tag, seed)
            expected = known[str(p)]["sha256"]
            checks[str(p)] = expected
            if weights:
                require(sha(p) == expected, "Different model")
                ck = torch.load(p, map_location="cpu", weights_only=True)
                require(ck["mode"] == tag and ck["seed"] == seed, "Training mode")
                require(
                    ck["steps"] == ck["history"][-1]["through"] == 16000 and ck["batch"] == 192,
                    "Fit incomplete",
                )
                require(ck["teacher"] == sha(TEACHER) and ck["training"] == list(LEARN), "Backbone")
                for k, v in ck["modules"].items():
                    require(sha(Path(__file__).with_name(k + ".py")) == v, "Training sources")
                require(schedule is None or schedule == ck["receipt"], "Unequal training batches")
                schedule = ck["receipt"]
    require(set(known) == set(checks), "Incomplete model audit")
    return checks


def design(weights=False):
    require(
        sha(clock.LOCK) == "cd82631c1ac55558324e29e5501f523a6efbe7ca3991db6cb8729c9605e8934a",
        "Sampling protocol",
    )
    parent = clock.design(weights)
    require(parent == read(clock.LOCK)["design"], "Parent dependencies changed")
    src = [
        Path("experiments/slip") / (k + ".py")
        for k in (
            "collect",
            "meter",
            "data",
            "model",
            "controller",
            "fit",
            "pilot",
            "pilot_report",
            "surface",
            "surface_report",
        )
    ]
    src.extend(
        [Path("experiments/tempo") / f"{k}.py" for k in ("swivel", "tournament", "curriculum")]
    )
    src.extend([TABLE, SPEC, COEFFICIENTS, DOC / "protocol.md", clock.LOCK])
    src.extend(OLD / f"{k}.json" for k in (*BUNDLES, "slip-practice"))
    return dict(
        models={**parent["models"], **validate_training(weights)},
        files={**parent["files"], **{str(p): sha(p) for p in src}},
        first=FIRST,
        accepted=read(SPEC)["seed"],
        contact=CONTACT,
        levels=list(LEVEL),
        starts=COUNT,
        groups=GROUPS,
        commands=STEPS,
        backbone=0,
        seeds=list(SEEDS),
        arms=list(ARMS),
        primary=[list(r) for r in PRIMARY],
        extra=[list(r) for r in EXTRA],
        bootstrap=BOOTSTRAP,
        draws=DRAWS,
    )


def check(weights=False):
    require(read(LOCK)["design"] == design(weights), "Protocol verification failed")
    return tables()


def relative(tag, seed, level, j):
    return Path(f"{tag}_s{seed}") / level / f"pair{j:03d}.npz"


def runs():
    yield "tempo", 0
    for seed in SEEDS:
        for tag in ARMS:
            yield tag, seed


def policy(tag, seed):
    return make(tag, fit=0, batch=COUNT, seed=seed, folder=OUT if seed == 0 else REPEATS)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@torch.no_grad()
def evaluate(directory, specs, tasks, coefficients, replay):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    for tag, seed in runs():
        model = None
        for j, (spec, cases, levels) in enumerate(zip(specs, tasks, coefficients, strict=True)):
            body = Body(**spec["body"])
            sim = Simulator(body, COUNT, "cuda")
            eye = None
            ref = load(directory / relative("tempo", 0, LEVEL[0], j)) if tag != "tempo" else None
            initial = None
            for level, mu in zip(LEVEL, levels, strict=True):
                f = directory / relative(tag, seed, level, j)
                sim.mu = mu
                if not f.exists():
                    require(not replay, "Expected complete trajectories")
                    if model is None:
                        model = policy(tag, seed)
                    if eye is None:
                        eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                    record = episode(model, sim, eye, cases, spec["rng"], steps=STEPS)
                    record.update(mu=np.float64(mu), rng=np.int64(spec["rng"]))
                    f.parent.mkdir(parents=True, exist_ok=True)
                    with f.with_suffix(".part").open("xb") as fp:
                        np.savez_compressed(fp, **record)
                    f.with_suffix(".part").replace(f)
                d = load(f)
                if ref is None:
                    ref = d
                inspect(d, mu, spec, cases, ref, initial)
                verify(sim, cases, d)
                if initial is None:
                    initial = d["actions"]
            if (j + 1) % 16 == 0:
                print(tag, seed, j + 1, "groups checked", flush=True)
        del model
        require(read(LOCK)["design"] == design(not replay), "Changed registration")


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("mode", choices=("export", "register", "verify", "run", "replay"))
    c.add_argument("--directory", type=Path, default=TRACES)
    opts = c.parse_args()
    if opts.mode == "export":
        require(not LOCK.exists() and not TRACES.exists(), "Study underway")
        DOC.mkdir(parents=True, exist_ok=True)
        clock.save(*draw(), SPEC, TABLE)
        write(COEFFICIENTS, coefficients())
        print(read(SPEC)["seed"], GROUPS, COUNT, len(list(runs())) * GROUPS * COUNT * len(LEVEL))
    else:
        if opts.mode == "register":
            require(not any(p.exists() for p in (LOCK, TRACES, opts.directory)), "Study underway")
            tables()
            write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design(True)))
        specs, tasks, values = check(opts.mode == "run")
        print("Registration", sha(LOCK), flush=True)
        if opts.mode in ("run", "replay"):
            evaluate(opts.directory, specs, tasks, values, opts.mode == "replay")
