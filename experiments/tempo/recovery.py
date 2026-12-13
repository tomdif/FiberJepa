"""Explore the cost of planning beyond a missed deadline on development tasks."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.replication.run import Inputs
from experiments.transfer.design import HOLD, STEPS
from experiments.transfer.records import require
from experiments.transfer.scene import Renderer, Simulator

from .budget import grade
from .pilots import ROOT, make

FOLDER = Path("results/tempo-recovery")
CAPS = (25, 26, 27, 28, 29, 30, 32, 35, 40, 45, 50, 60, 75, 100)
FIRST = STEPS - HOLD + 1


def deadline(mode, t, final=CAPS[-1]):
    """Keep the original clock or start a rolling 14-command horizon."""
    if mode == "resume" and t < STEPS:
        return FIRST
    if mode == "renew" and t < FIRST:
        return FIRST
    if mode == "slack" and t < FIRST:
        return FIRST + 4
    if mode == "even":
        return min(t + 10, final - HOLD + 1)
    return min(t + 14, final - HOLD + 1)


def trajectory(model, sim, canvas, cases, rng, mode):
    pg, _, qg = sim.scene(cases[:, 1])
    p, v, q = sim.scene(cases[:, 0])
    policy = Inputs(model, "rectified", rng)
    policy.reset(canvas.render(pg, qg))
    rows = []
    for t in range(CAPS[-1]):
        model.entry = deadline(mode, t)
        u = policy.act(canvas.render(p, q))
        p, v, q = sim.step(p, v, q, u)
        rows.append(torch.cat((u, p, v, q), 1))
    record = torch.stack(rows, 1).cpu().numpy()
    a = dict(
        zip(
            ("actions", "pusher", "velocity", "pose"),
            np.split(record, [2, 4, 6], axis=-1),
            strict=True,
        )
    )
    a["hold"] = grade(cases, sim.body, a["pose"])
    return a


def verify(sim, cases, x, old, mode):
    n = len(cases)
    keep = {"resume": STEPS, "renew": FIRST}.get(mode, 0)
    for k, dims in (("actions", 2), ("pusher", 2), ("velocity", 2), ("pose", 3)):
        require(x[k].shape == (n, CAPS[-1], dims) and np.isfinite(x[k]).all(), k)
        if keep:
            require(np.array_equal(old[k][:, :keep], x[k][:, :keep]), "Different shared prefix")
    require(np.abs(x["actions"]).max() <= 1, "Invalid command")
    hold = grade(cases, sim.body, x["pose"])
    require(np.array_equal(hold, x["hold"]), "Wrong hold")
    for k in CAPS:
        expected = np.where(hold <= k, hold, -1)
        require(
            np.array_equal(expected, grade(cases, sim.body, x["pose"][:, :k])), "Grading mismatch"
        )
    p, v, q = sim.scene(cases[:, 0])
    states = []
    for u in torch.as_tensor(x["actions"], device="cuda").unbind(1):
        p, v, q = sim.step(p, v, q, u)
        states.append(torch.cat([p, v, q], 1))
    expect = np.concatenate([x[k] for k in ("pusher", "velocity", "pose")], -1)
    require(np.array_equal(torch.stack(states, 1).cpu().numpy(), expect), "Replay")
    return np.array([np.sum((hold > 0) & (hold <= k)) for k in CAPS])


@torch.no_grad()
def run(arm, modes, draw, seed):
    torch.set_num_threads(2)
    settings, tasks = generate(draw, dict(DEV)[draw])
    label = f"{draw}_{arm}_s{seed}"
    for mode in modes:
        policy = make(arm, seed)
        root = FOLDER / mode / label
        root.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        totals = np.zeros(len(CAPS), dtype=int)
        for i, (spec, cases) in enumerate(zip(settings, tasks, strict=True)):
            file = root / f"trial{i:02d}.npz"
            body = Body(**spec["body"])
            sim = Simulator(body, COUNT, "cuda")
            if file.exists():
                with np.load(file, allow_pickle=False) as f:
                    records = dict(f)
            else:
                canvas = Renderer(body, Camera(**spec["camera"]), "cuda")
                records = trajectory(policy, sim, canvas, cases, spec["rng"], mode)
            with np.load(ROOT / label / file.name, allow_pickle=False) as old:
                totals += verify(sim, cases, records, old, mode)
            if not file.exists():
                with file.open("xb") as f:
                    np.savez_compressed(f, **records)
            print(mode, i, totals.tolist(), round(time.monotonic() - start, 1), flush=True)
        print(mode, "final", dict(zip(CAPS, totals.tolist(), strict=True)), flush=True)
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("arm")
    arg.add_argument("modes", nargs="+", choices=("resume", "renew", "roll", "slack", "even"))
    arg.add_argument("--draw", type=int, choices=dict(DEV), default=572923)
    arg.add_argument("--seed", type=int, default=0)
    run(**vars(arg.parse_args()))
