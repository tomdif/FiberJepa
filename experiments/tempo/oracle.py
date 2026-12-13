"""Replace only the forecast with true simulation increments on development.

A diagnostic with privileged access to the exact hidden state. This measures
the headroom of a particular sampling scheme and scorer. It is neither a
controller score nor an upper bound. No policy or training code imports it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.replication.run import Inputs, score
from experiments.transfer.design import STEPS
from experiments.transfer.records import require
from experiments.transfer.run import replay
from experiments.transfer.scene import Renderer, Simulator
from fiber.pro.model import next_state, rot
from fiber.pro.policy import Packed
from fiber.pro.search import circle

from .feasibility import DRAW
from .pilots import ROOT, make
from .witness import BASE

OUTPUT = Path("results/tempo-oracle")
PITCH = 224.0 / 512.0


def replacement(sim, search):
    def rollout(x, actions):
        p0, v0, q0 = (a.repeat_interleave(search.n, 0) for a in search.hidden)
        p, v, q = p0, v0, q0
        b0 = sim.center_pose(q0)
        # Retain the errors in the observed position and orientation. Only
        # the future changes in the three visible quantities are exact here.
        state = x
        rows = []
        for u in actions.unbind(1):
            p, v, q = sim.step(p, v, q, u)
            b = sim.center_pose(q)
            agent = x[:, :2] + (p - p0) * PITCH
            block = x[:, 2:4] + (b[:, :2] - b0[:, :2]) * PITCH
            angle = rot(x[:, 4:6], circle(b[:, 2:] - b0[:, 2:]))
            state = next_state(state, torch.cat([agent, block, angle], 1), u)
            rows.append(state)
        search.predicted = torch.stack(rows, 1)
        return search.predicted

    return rollout


@torch.no_grad()
def run(tag):
    torch.set_num_threads(2)
    settings, tables = generate(DRAW, dict(DEV)[DRAW])
    name = f"{DRAW}_{tag}_s0"
    root = OUTPUT / name
    root.mkdir(exist_ok=True, parents=True)
    base = make(tag, 0)
    base.solver = Packed(base.search, COUNT, False)
    start = time.monotonic()
    total = np.zeros(4, dtype=int)
    for j, (setting, table) in enumerate(zip(settings, tables, strict=True)):
        file = root / f"trial{j:02d}.npz"
        body = Body(**setting["body"])
        sim = Simulator(body, COUNT, "cuda")
        if not file.exists():
            eye = Renderer(body, Camera(**setting["camera"]), "cuda")
            probe = Simulator(body, COUNT * base.search.n, "cuda")
            base.model.rollout = replacement(probe, base.search)
            p, v, q = sim.scene(table[:, 0])
            pg, _, qg = sim.scene(table[:, 1])
            policy = Inputs(base, "rectified", setting["rng"])
            policy.reset(eye.render(pg, qg))
            steps = []
            for _ in range(STEPS):
                base.search.hidden = (p, v, q)
                action = policy.act(eye.render(p, q))
                p, v, q = sim.step(p, v, q, action)
                steps.append(torch.cat((action, p, v, q), 1))
            rows = torch.stack(steps, 1).cpu().numpy()
            require(np.isfinite(rows).all() and np.abs(rows[..., :2]).max() <= 1, "Oracle inputs")
            fields = ("actions", "pusher", "velocity", "pose")
            record = dict(zip(fields, np.split(rows, [2, 4, 6], axis=2), strict=True))
            with file.open("xb") as f:
                np.savez_compressed(f, **record, **score(table, body, record))
        with np.load(file, allow_pickle=False) as f:
            replay(sim, table, f)
            r = score(table, body, f)
            require(all(np.array_equal(r[k], f[k]) for k in r), "Bad scoring")
            win = f["hold"] > 0
        with np.load(ROOT / name / file.name, allow_pickle=False) as f:
            old = f["hold"] > 0
        total += (old.sum(), win.sum(), (win & ~old).sum(), (old & ~win).sum())
        print(j, total.tolist(), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default=BASE)
    run(**vars(p.parse_args()))
