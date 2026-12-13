"""Development-only policies that set a target arrival time before each replan.

No simulator access in the controller. Compare a nominal entry deadline
to a rolling lookahead and a move-by-move estimate from the learned clock.
All policies still have to hold the true target for ten commands.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.transfer.records import require
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import recovery_rule

from .development import BASE, pilot
from .statistics import grade

FOLDER = Path("results/tempo-pace")
STEPS = 40
CAPS = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 35, 40)
FIXED = {
    "recovery16": (16, 0),
    "seventeen": (17, 0),
    "twentyone": (21, 0),
    "rolling": (14, 14),
    "four": (16, 4),
    "eight": (16, 8),
    "twelve": (16, 12),
    "rush": (14, 5),
}


def deadline(name, t):
    """Return command number of the requested entry. No grades are observed."""
    if name not in FIXED:
        # Tell the conditional policy when the stricter target expires.
        return 16 if t < 21 else 64
    first, window = FIXED[name]
    if t >= first:
        return t + 14
    return max(first, t + window)


class Pacing:
    def __init__(self, base, tag):
        self.base = base
        self.tag = tag

    def __getattr__(self, k):
        return getattr(self.base, k)

    def reset(self, goal):
        self.base.reset(goal)
        self.edge = recovery_rule(self.n, self.device)
        self.override = torch.zeros(self.n, device=self.device, dtype=torch.bool)

    def act(self, rgb):
        p = self.base
        t = p.tick
        p.entry = deadline(self.tag, t)
        u = p.act(rgb)
        if t >= 16:
            u, self.override = self.edge.command(
                p.xyz, p.goal, p.geometry[:, 2:10], p.model.kernel, u, p.braking
            )
            p.warm.masked_fill_(self.override[:, None, None, None], 0)
            p.u = u
        return u


def episode(model, sim, eye, cases, rng, steps=STEPS):
    from experiments.replication.run import Inputs

    pg, _, qg = sim.scene(cases[:, 1])
    agent = Inputs(model, "rectified", rng)
    agent.reset(eye.render(pg, qg))
    p, v, q = sim.scene(cases[:, 0])
    data = []
    for t in range(steps):
        u = agent.act(eye.render(p, q))
        p, v, q = sim.step(p, v, q, u)
        data.append(
            torch.cat(
                (u, p, v, q, agent.xyz[:, :6], agent.braking[:, None], agent.override[:, None]), 1
            )
        )
    x = torch.stack(data, 1).cpu().numpy()
    require(np.isfinite(x).all() and np.abs(x[..., :2]).max() <= 1, "Bounded controls")
    first, hold = grade(cases, sim.body, x[..., 6:9])
    result = dict(
        actions=x[..., :2],
        pusher=x[..., 2:4],
        velocity=x[..., 4:6],
        pose=x[..., 6:9],
        observation=x[..., 9:15],
        brake=x[..., 15].astype(bool),
        override=x[..., 16].astype(bool),
        goal=model.goal.cpu().numpy(),
        geometry=model.geometry.cpu().numpy(),
        first=first,
        hold=hold,
    )
    agent.collect(result)
    return result


def verify(sim, cases, result):
    p, v, q = sim.scene(cases[:, 0])
    states = []
    for a in torch.as_tensor(result["actions"], device=p.device).unbind(1):
        p, v, q = sim.step(p, v, q, a)
        states.append(torch.cat((p, v, q), 1))
    raw = np.concatenate([result[k] for k in ("pusher", "velocity", "pose")], -1)
    require(np.array_equal(torch.stack(states, 1).cpu().numpy(), raw), "State changed")
    first, hold = grade(cases, sim.body, result["pose"])
    require(
        np.array_equal(first, result["first"]) and np.array_equal(hold, result["hold"]), "Event"
    )
    return np.array([((hold > 0) & (hold <= n)).sum() for n in CAPS])


def make(tag, seed):
    if tag in FIXED:
        return Pacing(TempoPolicy(COUNT, "cuda", seed=seed, rectify=False), tag)
    from .fallback import adaptive

    return Pacing(adaptive(COUNT, seed, tag), tag)


@torch.no_grad()
def run(tags, draw, seed, directory, verify_only):
    from experiments.transfer.scene import Renderer, Simulator

    start = time.monotonic()
    torch.set_num_threads(2)
    settings, cases = generate(draw, dict(DEV)[draw])
    print("Draw", draw, "fit", seed, "limits", CAPS, flush=True)
    for label in tags:
        path = directory / pilot(draw, label, seed)
        if not verify_only:
            path.mkdir(parents=True, exist_ok=True)
        model = None
        counts = np.zeros(len(CAPS), int)
        for j, (s, rows) in enumerate(zip(settings, cases, strict=True)):
            f = path / f"trial{j:02d}.npz"
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            if not f.exists():
                require(not verify_only, "Absent trial")
                if model is None:
                    model = make(label, seed)
                eye = Renderer(body, Camera(**s["camera"]), "cuda")
                data = episode(model, sim, eye, rows, s["rng"])
                with f.with_suffix(".part").open("xb") as temp:
                    np.savez_compressed(temp, **data)
                f.with_suffix(".part").replace(f)
            with np.load(f, allow_pickle=False) as fp:
                data = dict(fp)
            if label == "recovery16":
                base = Path("results/tempo-dev") / pilot(draw, BASE, seed) / f.name
                with np.load(base, allow_pickle=False) as earlier:
                    require(
                        np.array_equal(data["actions"][:, :16], earlier["actions"][:, :16]),
                        "Prefix",
                    )
            counts += verify(sim, rows, data)
        print(label, counts.tolist(), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--draw", type=int, default=572923, choices=list(dict(DEV)))
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
