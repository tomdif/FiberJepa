"""Collect varied play near the command limits. Use only visual measurements.

A mixture of approach, sliding contact, sustained push, reversal and random
impulses covers the high speeds used in short episodes. Ground truth enters
only the simulation reset and rendering, never the choice of a command.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.contour.play import EPISODES, GROUPS, LENGTH, TRAIN, fingerprint, outline, reset
from experiments.transfer.design import CAMERAS
from fiber.contour.outline import read
from fiber.contour.pose import PhaseSensor
from fiber.pro.model import rot
from fiber.pro.optics import Moments
from fiber.pro.search import circle, cross, unit

DRAW = 17482831


def start(rng, body, count):
    """Include a second stratum of starts close to the edge of the board."""
    m = count // 5
    basic = reset(rng, body, count - m)
    edge = []
    seen = 0
    while seen < m:
        pool = reset(rng, body, count)
        a = pool[:, 4]
        points = body.corners - body.com
        c, s = np.cos(a[:, None]), np.sin(a[:, None])
        x = pool[:, 2:3] + c * points[:, 0] - s * points[:, 1]
        y = pool[:, 3:4] + s * points[:, 0] + c * points[:, 1]
        reach = np.maximum(np.abs(x - 255.5), np.abs(y - 255.5)).max(1)
        edge.append(pool[reach > 232])
        seen += len(edge[-1])
    return np.vstack((basic, np.concatenate(edge)[:m]))


def square(v):
    return v / v.abs().amax(-1, keepdim=True).clamp_min(1e-5)


def commands(code, last, noise, t):
    # Preserve the initial side preference for a few commands so the learner
    # sees sustained glancing pushes as well as motion through the centroid.
    z = noise[:, t]
    old = noise[:, (t // 4) * 4]
    delta = code[:, 2:4] - code[:, :2]
    side = cross(unit(delta))
    aim = delta + side * (old[:, 0:1] - 0.5) * 52
    near = delta.norm(dim=1, keepdim=True) < 42
    radius = torch.where(near, 2.20, 0.68)
    seek = square(rot(unit(aim), circle((z[:, 1:2] - 0.5) * radius)))
    seek = torch.where(z[:, 2:3] < 0.27, seek.sign(), seek)
    carry = torch.where((t > 0) & (z[:, 3:4] < 0.36), 0.69, 0.0)
    keep = carry * last + (1.0 - carry) * seek
    fast = square(keep)
    fast = torch.where(near & (z[:, 4:5] < 0.09), -fast, fast)
    drive = torch.where(z[:, 5:6] < 0.68, fast, keep * z[:, 6:7])
    perturb = 2.0 * z[:, 7:9] - 1.0
    return torch.where(z[:, 9:10] < 0.09, perturb, drive + 0.095 * perturb).clamp(-1.0, 1.0)


@torch.no_grad()
def produce(name="saturated", device="cuda", draw=DRAW):
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    root = Path("data/contour") / name
    root.mkdir(exist_ok=False, parents=True)
    rng = np.random.Generator(np.random.PCG64(draw))
    tracker = PhaseSensor(Moments(device, trim=42), device)
    clock = time.monotonic()
    meta = []
    for i in range(GROUPS):
        body = outline(rng)
        starts = start(rng, body, EPISODES)
        noise = torch.as_tensor(rng.random((EPISODES, LENGTH, 10), dtype=np.float32), device=device)
        sim = Simulator(body, EPISODES, device)
        eye = Renderer(body, CAMERAS["original"], device)
        p, v, q = sim.scene(starts)
        im = eye.render(p, q)
        geometry = read(im.cpu().numpy())
        tracker.calibrate(im, torch.as_tensor(geometry, device=device))
        code = tracker(im)
        last = torch.zeros(EPISODES, 2, device=device)
        z, a = [code], []
        for t in range(LENGTH):
            last = commands(code, last, noise, t)
            a.append(last)
            p, v, q = sim.step(p, v, q, last)
            code = tracker(eye.render(p, q))
            z.append(code)
        obs, actions = (torch.stack(seq, 1).cpu().numpy() for seq in (z, a))
        boxes = geometry[:, 2:10]
        path = root / f"group{i:03d}.npz"
        if not all(np.isfinite(x).all() for x in (obs, boxes, actions)):
            raise ValueError(path)
        np.savez_compressed(path, code=obs, action=actions, boxes=boxes)
        meta.append(
            dict(
                index=i,
                body=asdict(body),
                split="train" if i < TRAIN else "validation",
                digest=fingerprint(obs, actions, boxes),
            )
        )
        if (i + 1) % 10 == 0:
            print(i + 1, round(time.monotonic() - clock, 1), flush=True)
    report = dict(draw=draw, groups=meta, phase_lock=True, collection="saturated")
    (root / "play.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="saturated")
    parser.add_argument("--draw", type=int, default=DRAW)
    produce(**vars(parser.parse_args()))
