"""Identify frictional sliding options in a separate idealized contact experiment.

Place the fingertip above an accessible face of the L. Act for ten commands
with a fixed inward command and varied tangential speed. The known positions
are privileged. This study only informs the design of an RGB recovery routine.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import require

from .corner_set import Body, suite

RATES = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.26, 0.32, 0.40, 0.55, 0.75, 1)
TAPS = (0.10, 0.30, 0.55, 0.80)
DEPTHS = (0.25, 0.50, 1.0)
LENGTH = 10


def samples(body):
    b = replace(body, offset=-abs(body.offset))
    rng = np.random.default_rng(901985)
    angle = rng.uniform(-0.035, 0.035, 48)
    gap = rng.uniform(1.0, 10.0, (len(angle), 2))
    from experiments.transfer.design import planar

    q = 7 + gap - planar(b.corners - b.com, angle[:, None]).min(1)
    pre = np.column_stack((q, angle))
    # Index x or y is the axis normal to the contacted face.
    ix, k, d, t, r = np.indices((2, len(pre), len(DEPTHS), len(TAPS), len(RATES))).reshape(5, -1)
    q = pre[k]
    corners = planar(b.corners - b.com, q[:, None, 2]) + q[:, None, :2]
    high = corners.reshape(len(q), 2, 4, 2).max(2)
    n = np.arange(len(ix))
    contact = high[n, 1 - ix, ix] + 18
    near = high[n, ix, 1 - ix] + 18
    far = high[n, 1 - ix, 1 - ix]
    center = near + (far - near) * np.asarray(TAPS)[t]
    finger = np.empty_like(q[:, :2])
    finger[n, ix], finger[n, 1 - ix] = contact, center
    u = np.empty_like(finger)
    u[n, ix], u[n, 1 - ix] = -np.asarray(DEPTHS)[d], np.asarray(RATES)[r]
    require(np.all(b.valid_pusher(finger, q)) and np.all((far - near) >= 0), "Unusable face")
    return b, np.column_stack((finger, q)).astype("f"), u.astype("f"), ix, gap[k, 1 - ix]


def displacement(data, body, ix):
    from experiments.transfer.design import planar

    corners = planar(body.corners, data[:, :, None, 2]) + data[:, :, None, :2]
    gap = corners.min(2) - 7
    return gap[np.arange(len(ix)), :, 1 - ix]


def summary(gains):
    view = gains.reshape(-1, 2, 48, len(DEPTHS), len(TAPS), len(RATES), LENGTH)
    for axis in (0, 1):
        for j, depth in enumerate(DEPTHS):
            delta = view[:, axis, :, j].max(-1)
            effect = delta.mean((0, 1))
            index = np.unravel_index(effect.argmax(), effect.shape)
            print(
                "face",
                axis,
                "pressure",
                depth,
                "tap",
                TAPS[index[0]],
                "rate",
                RATES[index[1]],
                effect.max(0).round(1),
                flush=True,
            )


@torch.no_grad()
def run(output=None, replay=None):
    from experiments.transfer.scene import Simulator

    gains, poses = [], []
    for setting in suite()[0]:
        b, scene, u, ix, before = samples(Body(**setting["body"]))
        sim = Simulator(b, len(scene), "cuda")
        p, v, q = sim.scene(scene)
        states = []
        control = torch.tensor(u, device="cuda")
        for _ in range(LENGTH):
            p, v, q = sim.step(p, v, q, control)
            states.append(q)
        data = torch.stack(states, 1).cpu().numpy()
        gains.append(displacement(data, b, ix) - before[:, None])
        poses.append(data)
    gain = np.stack(gains)
    summary(gain)
    if output:
        with output.open("xb") as f:
            np.savez_compressed(
                f, pose=np.stack(poses), gain=gain, rates=RATES, taps=TAPS, depths=DEPTHS
            )
    if replay:
        with np.load(replay, allow_pickle=False) as raw:
            require(np.array_equal(raw["pose"], poses), "Changed trajectories")
            require(np.array_equal(raw["gain"], gain), "Changed travel")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--replay", type=Path)
    run(**vars(cli.parse_args()))
