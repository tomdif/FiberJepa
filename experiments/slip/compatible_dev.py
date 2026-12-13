"""Evaluate contact agreement on the calibration pilot only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.pacing import episode, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import require

from .compatible import CHECKS, build
from .pilot_report import inspect
from .reuse import calibration
from .reuse_pilot import COUNT, GROUPS, LEVELS, LEVELS_USED, STEPS, counter, pilot, sample
from .surface import load

FOLDER = Path("results/slip/compatible")
OPTIONS = tuple(k + key for k in CHECKS for key in ("", "_wrong"))


@torch.no_grad()
def collect(out, limit=GROUPS):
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
            for arm in OPTIONS:
                path = out / arm / f"level{mu}/pair{j:03d}.npz"
                style = arm.removesuffix("_wrong")
                source = counter(mu) if arm.endswith("_wrong") else mu
                prior = calibration(model, pilot(source, donor))
                model.solver.bind(style, prior)
                if not path.exists():
                    d = episode(model, env, eye, tasks[j], spec["rng"], steps=STEPS)
                    d.update(
                        mu=np.float64(LEVELS[mu]),
                        rng=np.int64(spec["rng"]),
                        prior=prior.cpu().numpy(),
                        history=torch.stack(model.solver.log, 1).cpu().numpy(),
                    )
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.with_suffix(".part").open("wb") as f:
                        np.savez_compressed(f, **d)
                    path.with_suffix(".part").replace(path)
                d = load(path)
                initial = None if style == "hint" else base["actions"]
                inspect(d, env.mu, spec, tasks[j], base, initial)
                verify(env, tasks[j], d)
                require(np.array_equal(d["prior"], prior.cpu().numpy()), "Source")
        print("Verified", j + 1, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("--out", type=Path, default=FOLDER)
    c.add_argument("--limit", type=int, default=GROUPS)
    collect(**vars(c.parse_args()))
