"""Fresh pairs of jobs with a prior task at the same or the other contact grip."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.pacing import episode, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import read, require, sha, write

from . import surface
from .compatible import build
from .compatible_report import verify_memory
from .pilot_report import inspect
from .reuse import STEPS as PREFIX
from .reuse import calibration
from .reuse_report import identical
from .surface import COUNT, SEEDS, STEPS, clock, load

FIRST, CONTACT, BOOTSTRAP = 786037846, 732115691, 337876352
GROUPS, DRAWS = 128, 100000
POLICIES = ("carry", "fade", "late", "agree")
ARMS = ("reset", *(a + b for a in POLICIES for b in ("", "_wrong")))
LEVEL = ("lower", "higher")
DOC = Path("benchmarks/slip/continuity")
LOCK, SPEC, TABLE, COEFFICIENTS = (
    DOC / k for k in ("lock.json", "settings.json", "cases.csv", "grip.json")
)
TRACES = Path("results/slip/continuity")
LEAD = "previous"
PRIMARY = (
    ("carry", "reset"),
    ("agree", "reset"),
    ("agree_wrong", "late_wrong"),
    ("agree_wrong", "reset"),
    ("either", "reset"),
)
EXTRA = (
    ("fade", "reset"),
    ("fade_wrong", "reset"),
    ("carry_wrong", "reset"),
    ("late", "reset"),
    ("late_wrong", "reset"),
    ("agree", "late"),
    ("agree", "carry"),
    ("agree_wrong", "carry_wrong"),
    ("agree", "fade"),
    ("agree_wrong", "fade_wrong"),
    ("agree", "agree_wrong"),
    ("carry", "carry_wrong"),
)


def draw():
    return clock.fresh(FIRST, 2 * GROUPS, (clock, surface))


def coefficients():
    rng = np.random.Generator(np.random.PCG64(CONTACT))
    exclude = set(np.asarray([*surface.FRICTION, *surface.LEVELS], dtype=np.float32))
    exclude.update(np.asarray(read(surface.COEFFICIENTS), dtype=np.float32).ravel())
    values = []
    for _ in range(GROUPS):
        row = []
        for lo, hi in ((0.04, 0.24), (0.40, 0.95)):
            while True:
                n = np.float32(rng.uniform(lo, hi))
                if n not in exclude:
                    break
            exclude.add(n)
            row.append(float(n))
        values.append(row)
    return values


def tables():
    specs, tasks = clock.checked(*draw(), SPEC, TABLE)
    grips = coefficients()
    require(grips == read(COEFFICIENTS), "Grips")
    return specs, tasks, grips


def runs():
    yield LEAD, 0
    for seed in SEEDS:
        for arm in ARMS:
            yield arm, seed


def design(weights=False):
    require(
        sha(surface.LOCK) == "b94bab2f690ef0a78a1827d6cb609128c04da6a30917b2daaf63f6e0e8187caa",
        "Parent",
    )
    parent = surface.design(weights)
    require(parent == read(surface.LOCK)["design"], "Parent changed")
    files = [surface.LOCK, TABLE, SPEC, COEFFICIENTS, DOC / "protocol.md"]
    files.extend(
        Path("experiments/slip") / (k + ".py")
        for k in (
            "reuse",
            "reuse_pilot",
            "reuse_report",
            "probe",
            "compatible",
            "compatible_dev",
            "compatible_report",
            "continuity",
            "continuity_report",
        )
    )
    files.extend(
        DOC.parent / name / "summary.json" for name in ("calibration", "compatible", "swap")
    )
    return dict(
        files={**parent["files"], **{str(x): sha(x) for x in files}},
        models=parent["models"],
        groups=GROUPS,
        first=FIRST,
        accepted=read(SPEC)["seed"],
        contact=CONTACT,
        count=COUNT,
        prefix=PREFIX,
        commands=STEPS,
        runs=list(map(list, runs())),
        primary=list(map(list, PRIMARY)),
        extra=list(map(list, EXTRA)),
        bootstrap=BOOTSTRAP,
        draws=DRAWS,
    )


def check(weights=False):
    require(design(weights) == read(LOCK)["design"], "Different registration")
    return tables()


def location(arm, seed, k, j):
    return Path(f"{arm}_s{seed}") / LEVEL[k] / f"pair{j:03d}.npz"


def route(arm, k):
    donor = 1 - k if arm.endswith("_wrong") else k
    style = arm.removesuffix("_wrong")
    if arm in ("reset", LEAD):
        return "reset", None
    require(style in POLICIES, "Unknown arm")
    return style, donor


def audit(d, ref, cache, mu, k, arm, spec, cases):
    style, source = route(arm, k)
    first, last = inspect(d, mu, spec, cases, ref, None)
    verify_memory(d, style)
    if source is None:
        require(not d["prior"].any(), "Reset with evidence")
    else:
        identical(cache, ("source", source), d["prior"])
    identical(cache, (style, source), d["actions"][:, 0])
    if style in ("late", "agree"):
        require(np.array_equal(d["actions"][:, 0], ref["actions"][:, 0]), "Premature influence")
    return first, last


@torch.no_grad()
def evaluate(folder, specs, tasks, grips, replay):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    for role, seed in ((LEAD, 0), *(("target", s) for s in SEEDS)):
        earlier = role == LEAD
        model = build("visual", seed)
        for j, levels in enumerate(grips):
            entry = j if earlier else j + GROUPS
            spec, cases = specs[entry], tasks[entry]
            body = Body(**spec["body"])
            sim = Simulator(body, COUNT, "cuda")
            eye = None
            if not earlier:
                initial = [
                    calibration(model, load(folder / location(LEAD, 0, k, j))) for k in range(2)
                ]
            cache = {}
            ref = None
            for arm in (LEAD,) if earlier else ARMS:
                for k, mu in enumerate(levels):
                    style, source = route(arm, k)
                    hidden = (
                        torch.zeros_like(model.solver.total) if source is None else initial[source]
                    )
                    model.solver.bind(style, hidden)
                    sim.mu = mu
                    file = folder / location(arm, seed, k, j)
                    if not file.exists():
                        require(not replay, "Missing record for replay")
                        if eye is None:
                            eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                        r = episode(model, sim, eye, cases, spec["rng"], steps=STEPS)
                        r.update(
                            rng=np.int64(spec["rng"]),
                            mu=np.float64(mu),
                            prior=hidden.cpu().numpy(),
                            history=torch.stack(model.solver.log, 1).cpu().numpy(),
                        )
                        file.parent.mkdir(exist_ok=True, parents=True)
                        with file.with_suffix(".part").open("wb") as f:
                            np.savez_compressed(f, **r)
                        file.with_suffix(".part").replace(file)
                    d = load(file)
                    if ref is None:
                        ref = d
                    require(
                        np.array_equal(d["prior"], hidden.cpu().numpy()),
                        "Different first task summary",
                    )
                    audit(d, ref, cache, mu, k, arm, spec, cases)
                    verify(sim, cases, d)
            if (j + 1) % 8 == 0:
                print("Verified", role, seed, j + 1, flush=True)
        del model
        require(design(True) == read(LOCK)["design"], "Hardware run changed inputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("export", "register", "verify", "run", "replay"))
    cli.add_argument("--directory", type=Path, default=TRACES)
    a = cli.parse_args()
    if a.mode == "export":
        require(not LOCK.exists() and not TRACES.exists(), "Study underway")
        DOC.mkdir(exist_ok=True, parents=True)
        clock.save(*draw(), SPEC, TABLE)
        write(COEFFICIENTS, coefficients())
        print(read(SPEC)["seed"], GROUPS * len(LEVEL) * len(list(runs())) * COUNT)
    else:
        if a.mode == "register":
            require(not any(k.exists() for k in (LOCK, TRACES, a.directory)), "Study underway")
            tables()
            write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design(True)))
        inputs = check(a.mode in ("run", "replay"))
        print("Registration", sha(LOCK), flush=True)
        if a.mode in ("run", "replay"):
            evaluate(a.directory, *inputs, a.mode == "replay")
