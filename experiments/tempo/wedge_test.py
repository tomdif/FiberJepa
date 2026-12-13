"""Contact mechanics after a corner slide. Idealized starts with known poses.

The actual controller sees image estimates only. This separate physics
probe asks when a fingertip can start wedging under the opened tip.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.design import planar
from experiments.transfer.records import require

from .corner_set import Body, suite

GAPS = np.arange(11, 24, dtype=float)
PRESS = (-0.07, 0.0, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0)
DRIVE = (0.2, 0.45, 0.65, 0.85, 1.0)
COUNT = 16
DURATION = 9
LAYOUT = (2, COUNT, len(GAPS), len(PRESS), len(DRIVE))


def init(body):
    b = replace(body, offset=-abs(body.offset))
    rng = np.random.default_rng(7105608)
    theta = rng.uniform(-0.04, 0.04, COUNT)
    edge = rng.uniform(1.1, 7, COUNT)
    i, j, k, m, n = np.indices(LAYOUT).reshape(5, -1)
    index = np.arange(len(i))
    tilt = theta[j]
    delta = planar(b.corners - b.com, tilt[:, None])
    origin = 7 + edge[j, None] - delta.min(1)
    tip = np.where(i == 0, 1, 7)
    origin[index, 1 - i] = 7 + GAPS[k] - delta[index, tip, 1 - i]
    view = np.column_stack([origin, tilt])
    finger = np.full_like(origin, 22.1)
    finger[index, i] = origin[index, i] + delta.max(1)[index, i] + 17.5
    control = np.zeros_like(origin)
    control[index, i] = -np.asarray(DRIVE)[n]
    control[index, 1 - i] = -np.asarray(PRESS)[m]
    require(b.valid_pose(view).all() and b.valid_pusher(finger, view).all(), "Probe positions")
    return b, np.column_stack((finger, view)).astype("f"), control.astype("f")


def freed(b, poses):
    corners = planar(b.corners, poses[..., None, 2]) + poses[..., None, :2]
    return corners.min(-2).max(-1) - 7


def report(margin):
    ok = margin.reshape((-1, *LAYOUT, DURATION)).max(-1) >= 30
    chance = ok.mean((0, 1, 2))
    for gap, row in zip(GAPS, chance, strict=True):
        i, j = np.unravel_index(row.argmax(), row.shape)
        print(gap, PRESS[i], DRIVE[j], round(row[i, j], 3), row[:, -1].round(2), flush=True)


@torch.no_grad()
def run(output=None, replay=None):
    from experiments.transfer.scene import Simulator

    poses = []
    for setting in suite()[0]:
        body, start, u = init(Body(**setting["body"]))
        sim = Simulator(body, len(start), "cuda")
        p, v, q = sim.scene(start)
        control = torch.tensor(u, device="cuda")
        frames = []
        for _ in range(DURATION):
            p, v, q = sim.step(p, v, q, control)
            frames.append(q)
        poses.append(torch.stack(frames, 1).cpu().numpy())
    if output:
        with output.open("xb") as f:
            np.savez_compressed(f, pose=poses)
    if replay:
        with np.load(replay, allow_pickle=False) as fp:
            require(np.array_equal(fp["pose"], poses), "Changed wedge probes")
    report(margins(poses))


def margins(poses):
    return np.stack(
        [freed(init(Body(**s["body"]))[0], p) for s, p in zip(suite()[0], poses, strict=True)]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--replay", type=Path)
    run(**vars(cli.parse_args()))
