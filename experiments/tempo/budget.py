"""Additional-time diagnostic. The strict score still uses the first 25 commands.

Rebuild each original command and state before continuing the episode. At
command 26 the planner can again look up to 14 steps forward. The extra
commands share the ten-step hold test and count no initial observations.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV, TRACES, key, load
from experiments.replication.design import COUNT, Body, Camera, errors, generate
from experiments.replication.run import Inputs
from experiments.transfer.design import ANGLE, HOLD, POSITION, SEEDS, STEPS
from experiments.transfer.records import require
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy

from .pilots import ROOT

CAPS = (25, 26, 27, 28, 30, 32, 35, 40, 45, 50, 60)
OUT = Path("results/time-budget")


def grade(cases, body, pose):
    d, a = errors(cases, body, pose)
    ok = (d <= POSITION) & (a <= ANGLE)
    holds = np.lib.stride_tricks.sliding_window_view(ok, HOLD, axis=1).all(-1)
    return np.where(holds.any(1), holds.argmax(1) + HOLD, -1)


def earlier(panel, seed, i, pilot=None):
    if panel == "development":
        p = ROOT / f"572923_{pilot or 'contour'}_s{seed}" / f"trial{i:02d}.npz"
    else:
        p = TRACES / key(panel, i, "contour", seed) / "trajectory.npz"
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def scenes(panel):
    return generate(572923, dict(DEV)[572923]) if panel == "development" else load(panel)


def verify(sim, cases, old, x):
    n = len(cases)
    for k, dims in (("actions", 2), ("pusher", 2), ("velocity", 2), ("pose", 3)):
        require(x[k].shape == (n, CAPS[-1], dims) and np.isfinite(x[k]).all(), k)
        require(np.array_equal(old[k], x[k][:, :STEPS]), "Different initial 25 steps")
    require(np.abs(x["actions"]).max() <= 1, "Action range")
    hold = grade(cases, sim.body, x["pose"])
    require(np.array_equal(hold, x["hold"]), "Hold discrepancy")
    p, v, q = sim.scene(cases[:, 0])
    u = torch.as_tensor(x["actions"], device="cuda")
    states = []
    for a in u.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        states.append(torch.cat((p, v, q), 1))
    expect = np.concatenate([x[k] for k in ("pusher", "velocity", "pose")], -1)
    require(np.array_equal(torch.stack(states, 1).cpu().numpy(), expect), "Replay")
    return np.array([((hold > 0) & (hold <= cap)).sum() for cap in CAPS])


@torch.no_grad()
def run(panel, seeds, pilot=None):
    torch.set_num_threads(2)
    settings, tables = scenes(panel)
    clock = time.monotonic()
    for seed in seeds:
        if pilot is None:
            policy = ContourPolicy(COUNT, "cuda", f"models/contour_{seed}.pt", rectify=False)
        else:
            require(panel == "development", "Only run pilots on the development panel")
            from .pilots import make

            policy = make(pilot, seed)
        folder = OUT / (pilot or panel) / f"s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        totals = np.zeros(len(CAPS), int)
        for i, (s, cases) in enumerate(zip(settings, tables, strict=True)):
            path = folder / f"trial{i:02d}.npz"
            old = earlier(panel, seed, i, pilot)
            b = Body(**s["body"])
            sim = Simulator(b, COUNT, "cuda")
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    x = dict(f)
                totals += verify(sim, cases, old, x)
                continue
            canvas = Renderer(b, Camera(**s["camera"]), "cuda")
            wrap = Inputs(policy, "rectified", s["rng"])
            p, v, q = sim.scene(cases[:, 0])
            pg, _, qg = sim.scene(cases[:, 1])
            policy.entry = STEPS - HOLD + 1
            wrap.reset(canvas.render(pg, qg))
            frames = []
            for t in range(CAPS[-1]):
                if t >= STEPS:
                    policy.entry = t + min(CAPS[-1] - HOLD + 1 - t, policy.search.h)
                u = wrap.act(canvas.render(p, q))
                p, v, q = sim.step(p, v, q, u)
                frames.append(torch.cat((u, p, v, q), 1))
            a = torch.stack(frames, 1).cpu().numpy()
            x = dict(
                zip(
                    ("actions", "pusher", "velocity", "pose"),
                    np.split(a, [2, 4, 6], axis=-1),
                    strict=True,
                )
            )
            x["hold"] = grade(cases, b, x["pose"])
            totals += verify(sim, cases, old, x)
            with path.open("xb") as f:
                np.savez_compressed(f, **x)
            print(panel, seed, i, totals.tolist(), round(time.monotonic() - clock, 1), flush=True)
        print(panel, seed, "final", CAPS, totals.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "fresh", "prior"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[0])
    p.add_argument("--pilot")
    run(**vars(p.parse_args()))
