"""Visual recovery sweep on two development jams only.

Replay the initial controller to the 26th action, then fork the observations
into different feedback laws. A zero command stands in for normal planning
while testing whether a gap opens. These are development diagnostics.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import Body, Camera, generate
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy
from fiber.pro.model import initial, next_state
from fiber.tempo.edge import estimate
from fiber.tempo.ratchet import Ratchet

from .feasibility import DRAW
from .pilots import ROOT
from .witness import BASE

FOLDER = Path("results/tempo-ratchet")
ROW = ((8, 8), (17, 24))


def scan(mode):
    if mode == 0:
        return dict(
            rate=[0.075, 0.13, 0.23, 0.34],
            target=[0.06, 0.34, 0.60],
            feedback=[0.0, 0.026, 0.059, 0.105],
            bias=[-1.0, 1.0, 3.5],
            repeat=[False, True],
            flip=[False, True],
        )
    if mode == 1:
        return dict(
            rate=[0.09, 0.16, 0.28, 0.39],
            target=[-0.1, 0.05, 0.18],
            feedback=[0.02, 0.038, 0.067],
            bias=[-0.5, 1.8, 3.5, 5.5],
            width=[5.0, 8.5],
            repeat=[False, True],
        )
    if mode == 2:
        return dict(
            rate=[0.027, 0.045, 0.059, 0.068, 0.078, 0.09, 0.104, 0.123],
            target=[0.0, 0.12, 0.36, 0.58],
            limit=[6, 9, 14, 21, 30],
            feedback=[0.019, 0.037],
            bias=[1.5, 3.0],
            width=[8.4],
            repeat=[True],
            duration=[53],
            slip=[6.0],
        )
    if mode == 3:
        return dict(
            rate=[0.045, 0.075, 0.09, 0.11],
            target=[0.0, 0.19, 0.45],
            limit=[9, 15],
            feedback=[0.024],
            bias=[0.0, 2.5],
            width=[6.0, 7.8],
            repeat=[True],
            duration=[53],
            push=[0.14, 0.48, 0.83],
            warmup=[2, 8],
        )
    raise ValueError(mode)


@torch.no_grad()
def sweep(j, k, config, source, count=192):
    settings, tables = generate(DRAW, dict(DEV)[DRAW])
    settings, tables = settings[j], tables[j]
    b = Body(**settings["body"])
    eye = Renderer(b, Camera(**settings["camera"]), "cuda")
    sim = Simulator(b, 1, "cuda")
    pg, _, qg = sim.scene(tables[k : k + 1, 1])
    leg = ContourPolicy(1, "cuda", f"models/{source.split('-')[0]}_0.pt", graph=False)
    leg.reset(eye.render(pg, qg))
    with np.load(ROOT / f"{DRAW}_{source}_s0" / f"trial{j:02d}.npz") as f:
        states = [
            torch.as_tensor(f[key][k : k + 1, 24], device="cuda")
            for key in ("pusher", "velocity", "pose")
        ]
        last = torch.as_tensor(f["actions"][k : k + 1, 24], device="cuda")
        img = eye.render(
            *(torch.as_tensor(f[key][k : k + 1, 23], device="cuda") for key in ("pusher", "pose"))
        )
        at = initial(leg.sensor(leg.board(img)))
    grid = leg.board.grid
    records = []
    for row in range(0, len(config), count):
        rows = config[row : row + count]
        n = len(rows)
        kw = {
            name: torch.as_tensor(np.asarray(vals), device="cuda")
            for name, vals in zip(config.dtype.names, zip(*rows, strict=True), strict=True)
        }
        leg.board.grid = grid.expand(n, -1, -1, -1)
        boxes = leg.geometry[:, 2:10].expand(n, -1)
        sim = Simulator(b, n, "cuda")
        push = Ratchet(n, "cuda", **kw)
        push.wait += 1
        p, v, q = [s.repeat(n, 1) for s in states]
        observable = at.repeat(n, 1)
        u = last.repeat(n, 1)
        collect = []
        for t in range(54 if "duration" in config.dtype.names else 43):
            z = leg.sensor(leg.board(eye.render(p, q)))
            observable = next_state(observable, z, u)
            quiet = torch.zeros_like(u)
            u, used = push.command(
                observable,
                leg.goal,
                boxes,
                leg.model.kernel,
                quiet,
                torch.zeros(n, device="cuda", dtype=torch.bool),
            )
            lo, hi, _ = estimate(observable, boxes)
            gap = lo.amin(1)
            collect.append(
                torch.cat(
                    [p, q, u, gap, push.index[:, None], push.phase[:, None], used[:, None]], 1
                )
            )
            p, v, q = sim.step(p, v, q, u)
        records.append(torch.stack(collect, 1).cpu().numpy())
    return np.concatenate(records)


def run(mode=0, source=BASE + "-school-lots"):
    torch.set_num_threads(2)
    space = scan(mode)
    dtype = [
        (k, np.bool_ if isinstance(vals[0], bool) else np.float32) for k, vals in space.items()
    ]
    params = np.array(list(itertools.product(*space.values())), dtype=dtype)
    FOLDER.mkdir(exist_ok=True, parents=True)
    report = []
    for j, k in ROW:
        path = FOLDER / f"{mode}_{source}_{j}_{k}.npz"
        if path.exists():
            with np.load(path) as f:
                assert np.array_equal(params, f["params"])
                r = f["trace"]
        else:
            r = sweep(j, k, params, source)
            with path.open("xb") as f:
                np.savez_compressed(f, params=params, trace=r)
        gap = r[:, :, 7:9].max(-1)
        opened = gap > 15.5
        event = np.where(opened.any(1), 1 + opened.argmax(1), 100)
        best = np.argmax(gap.max(1))
        print(
            j,
            k,
            len(params),
            (event < 100).sum(),
            event.min(),
            np.round(gap.max(1).max(), 1),
            best,
            params[best],
            flush=True,
        )
        report.append((event, gap.max(1)))
    e = np.stack([a[0] for a in report], 1)
    v = np.stack([a[1] for a in report], 1)
    print("both", np.sum(e.max(1) < 100))
    for i in (e.max(1) + 0.2 * e.min(1) - np.clip(v.min(1), 0, 16)).argsort()[:8]:
        print(i, params[i], e[i], v[i].round(1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=int, default=0)
    p.add_argument("--source", default=BASE + "-school-lots")
    run(**vars(p.parse_args()))
