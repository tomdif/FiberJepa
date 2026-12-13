"""Controlled warm starts on previously seen grip problems. No fresh test access."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.pacing import episode, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import require

from .pilot import COUNT, GROUPS, LEVELS, RESULTS, STEPS, sample
from .pilot_report import inspect
from .reuse import build, calibration
from .surface import load

STYLES = ("reset", "carry", "guard", "fade")
LEVELS_USED = (0, 1, 3, 4)
OPTIONS = ("reset", "carry", "carry_wrong", "guard", "guard_wrong", "fade", "fade_wrong")
FOLDER = Path("results/slip/calibration")


def counter(grip):
    return 4 - grip


def pilot(level, j):
    return load(RESULTS / f"visual_s0/level{level}/pair{j:03d}.npz")


@torch.no_grad()
def collect(out, settings, limit=GROUPS):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    specs, tasks = sample()
    model = build("visual", 0)
    for j in range(limit):
        donor = (j + GROUPS // 2) % GROUPS
        spec = specs[j]
        body = Body(**spec["body"])
        env = Simulator(body, COUNT, "cuda")
        eye = Renderer(body, Camera(**spec["camera"]), "cuda")
        for mu in LEVELS_USED:
            env.mu = LEVELS[mu]
            base = pilot(mu, j)
            for arm in settings:
                file = out / arm / f"level{mu}/pair{j:03d}.npz"
                control = arm.removesuffix("_wrong")
                source = counter(mu) if arm.endswith("_wrong") else mu
                prior = calibration(model, pilot(source, donor))
                model.solver.bind(control, prior)
                if not file.exists():
                    d = episode(model, env, eye, tasks[j], spec["rng"], steps=STEPS)
                    d.update(
                        mu=np.float64(LEVELS[mu]),
                        rng=np.int64(spec["rng"]),
                        prior=prior.cpu().numpy(),
                        history=torch.stack(model.solver.log, 1).cpu().numpy(),
                    )
                    file.parent.mkdir(exist_ok=True, parents=True)
                    with file.with_suffix(".part").open("wb") as f:
                        np.savez_compressed(f, **d)
                    file.with_suffix(".part").replace(file)
                d = load(file)
                inspect(d, env.mu, spec, tasks[j], base, None)
                verify(env, tasks[j], d)
                require(np.array_equal(d["prior"], prior.cpu().numpy()), "Memory source")
                if arm == "reset":
                    require(np.array_equal(d["actions"], base["actions"]), "Reset control")
        print("Verified", j + 1, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--out", type=Path, default=FOLDER)
    c.add_argument("--settings", nargs="+", choices=OPTIONS, default=OPTIONS)
    c.add_argument("--limit", type=int, default=GROUPS)
    collect(**vars(c.parse_args()))
