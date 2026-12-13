"""Test a visual corner recovery on engineering draws only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.replication.run import Inputs
from experiments.transfer.records import require
from experiments.transfer.scene import Renderer, Simulator
from fiber.tempo.edge import Edge
from fiber.tempo.peel import Peel
from fiber.tempo.ratchet import Ratchet

from .budget import grade
from .pilots import ROOT, make
from .recovery import CAPS, FIRST, deadline, verify

PATH = Path("results/tempo-escape")


def render(policy, sim, eye, cases, rng, mode, start):
    pg, _, qg = sim.scene(cases[:, 1])
    p, v, q = sim.scene(cases[:, 0])
    observed = Inputs(policy, "rectified", rng)
    observed.reset(eye.render(pg, qg))
    edge = Edge(COUNT, "cuda", switch="swap" in mode)
    if mode in ("peel", "tip"):
        edge = Peel(COUNT, "cuda", mode)
    if mode == "ratchet":
        edge = Ratchet(COUNT, "cuda")
    if mode == "lift":
        edge = Ratchet(
            COUNT,
            "cuda",
            rate=0.068,
            target=0.12,
            limit=9,
            feedback=0.019,
            bias=1.5,
            width=8.4,
            repeat=True,
            duration=53,
            slip=6.0,
            stop_gap=12.0,
        )
    if mode == "crawl":
        edge = Ratchet(
            COUNT,
            "cuda",
            rate=0.045,
            target=0.35,
            limit=18,
            feedback=0.024,
            bias=2.5,
            width=7.8,
            repeat=True,
            duration=54,
            slip=6.0,
            stop_gap=12.0,
        )
    if mode == "ridge":
        edge = Ratchet(
            COUNT,
            "cuda",
            rate=0.045,
            target=0.35,
            limit=18,
            feedback=0.024,
            bias=2.5,
            width=7.8,
            repeat=True,
            duration=54,
            slip=6.0,
            stop_gap=12.0,
            tight=6.1,
            latest=14,
        )
    data = []
    keys = ["actions", "pusher", "velocity", "pose", "override", "face", "clock", "measured"]
    for step in range(CAPS[-1]):
        policy.entry = deadline("renew" if start == FIRST else "resume", step)
        base = observed.act(eye.render(p, q))
        use = torch.zeros_like(policy.braking)
        if step >= start and mode != "off":
            u, use = edge.command(
                policy.xyz,
                policy.goal,
                policy.geometry[:, 2:10],
                policy.model.kernel,
                base,
                policy.braking,
            )
            policy.warm.masked_fill_(use[:, None, None, None], 0)
            policy.u = u
        else:
            u = base
        p, v, q = sim.step(p, v, q, u)
        data.append(
            torch.cat(
                [
                    u,
                    p,
                    v,
                    q,
                    use[:, None],
                    edge.index[:, None],
                    edge.clock[:, None],
                    policy.xyz[:, :6],
                ],
                1,
            )
        )
    out = torch.stack(data, 1).cpu().numpy()
    records = dict(zip(keys, np.split(out, [2, 4, 6, 9, 10, 11, 12], axis=2), strict=True))
    records["hold"] = grade(cases, sim.body, records["pose"])
    return records


@torch.no_grad()
def run(arm, modes, start, draw, seed, focus):
    torch.set_num_threads(2)
    settings, tasks = generate(draw, dict(DEV)[draw])
    label = f"{draw}_{arm}_s{seed}"
    if focus:
        require(draw == 572923, "The examples are on the first engineering draw")
    for mode in modes:
        policy = make(arm, seed)
        root = PATH / f"{mode}{start}" / label
        root.mkdir(parents=True, exist_ok=True)
        tic = time.monotonic()
        totals = np.zeros(len(CAPS), dtype=np.int64)
        n = 0
        for j, (spec, cases) in enumerate(zip(settings, tasks, strict=True)):
            if focus and j not in (8, 17):
                continue
            path = root / f"trial{j:02d}.npz"
            body = Body(**spec["body"])
            sim = Simulator(body, COUNT, "cuda")
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    out = dict(f)
            else:
                eye = Renderer(body, Camera(**spec["camera"]), "cuda")
                out = render(policy, sim, eye, cases, spec["rng"], mode, start)
            with np.load(ROOT / label / path.name, allow_pickle=False) as original:
                totals += verify(sim, cases, out, original, "renew" if start == FIRST else "resume")
            if not path.exists():
                with path.open("xb") as f:
                    np.savez_compressed(f, **out)
            used = np.flatnonzero(out["override"].any((1, 2)))
            n += len(used)
            print(
                mode,
                j,
                totals.tolist(),
                used.tolist(),
                out["hold"][used].tolist(),
                np.flatnonzero(out["hold"] < 0).tolist(),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
        print("total", mode, totals.tolist(), n, flush=True)
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument(
        "modes",
        nargs="+",
        choices=("off", "slide", "swap", "peel", "tip", "ratchet", "lift", "crawl", "ridge"),
    )
    p.add_argument("--start", type=int, choices=(16, 25), default=25)
    p.add_argument("--draw", type=int, choices=dict(DEV), default=572923)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--focus", action="store_true")
    run(**vars(p.parse_args()))
