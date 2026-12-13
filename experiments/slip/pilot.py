"""Development only. One unknown grip for the entire 25-command episode."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, generate, validate
from experiments.tempo.pacing import episode, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import require

from .controller import make
from .data import OUT
from .model import MODES

DRAW = 510946253
GROUPS = 16
LEVELS = (0.055, 0.19, 0.30, 0.42, 0.83)
STEPS = 25
RESULTS = Path("results/slip/pilot")
RULES = {k: (k, {}) for k in ("tempo", *MODES)}
RULES.update(
    {
        "forget": ("shear", dict(forget=True)),
        "half": ("shear", dict(strength=0.5)),
        "local": ("shear", dict(limit=3)),
        "zero": ("shear", dict(strength=0.0)),
    }
)


def sample():
    specs, tasks = generate(DRAW, GROUPS)
    validate(specs, tasks, GROUPS)
    return specs, tasks


@torch.no_grad()
def evaluate(
    tags, specs, tasks, directory, fit, verify_only, factory, *, levels=LEVELS, verbose=True
):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    begin = time.monotonic()
    for tag in tags:
        policy = None
        for level, mu in enumerate(levels):
            path = directory / f"{tag}_s{fit}" / f"level{level}"
            if not verify_only:
                path.mkdir(parents=True, exist_ok=True)
            done = 0
            for j, (spec, cases) in enumerate(zip(specs, tasks, strict=True)):
                body = Body(**spec["body"])
                sim = Simulator(body, COUNT, "cuda")
                sim.mu = mu
                f = path / f"pair{j:03d}.npz"
                if not f.exists():
                    require(not verify_only, "Missing grip trial")
                    if policy is None:
                        policy = factory(tag, fit)
                    eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                    trace = episode(policy, sim, eye, cases, spec["rng"], steps=STEPS)
                    trace.update(mu=np.float64(mu), rng=np.int64(spec["rng"]))
                    with f.with_suffix(".part").open("xb") as fp:
                        np.savez_compressed(fp, **trace)
                    f.with_suffix(".part").replace(f)
                with np.load(f, allow_pickle=False) as fp:
                    record = dict(fp)
                require(record["actions"].shape == (COUNT, STEPS, 2), "Command shape")
                require(record["mu"] == mu and record["rng"] == spec["rng"], "Configuration")
                verify(sim, cases, record)
                require(not record["override"].any(), "Post-budget rule")
                done += int((record["hold"] > 0).sum())
            if verbose:
                print(
                    tag,
                    fit,
                    mu,
                    done,
                    len(tasks) * COUNT,
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
            else:
                print(tag, fit, level, "verified", len(tasks), flush=True)


def run(tags, fit, directory, folder, verify_only, limit):
    def factory(tag, fit):
        mode, kw = RULES[tag]
        return make(mode, fit, batch=COUNT, folder=folder, **kw)

    specs, tasks = sample()
    evaluate(tags, specs[:limit], tasks[:limit], directory, fit, verify_only, factory)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(RULES))
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=RESULTS)
    cli.add_argument("--folder", type=Path, default=OUT)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--limit", type=int, default=GROUPS, choices=range(1, GROUPS + 1))
    run(**vars(cli.parse_args()))
