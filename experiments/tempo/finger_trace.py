"""Reconstruct Sweep's internal phase from logged sensor observations.

This is for interpretation only. The archived commands drive the next
state. No signal from simulation enters the phase reconstruction.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.transfer.records import require
from fiber.pro.model import initial, next_state
from fiber.tempo.edge import axis, estimate
from fiber.tempo.sweep import tips

from .gap_probe import build


@torch.no_grad()
def reconstruct(data, kernel):
    observation, action, geometry, goal, brake = [
        torch.as_tensor(data[k], device="cpu")
        for k in ("observation", "actions", "geometry", "goal", "brake")
    ]
    boxes = geometry[:, 2:10]
    n, t = action.shape[:2]
    controller = build(n, "cpu", {})
    x = None
    log = []
    for j in range(t):
        z = observation[:, j]
        x = initial(z) if x is None else next_state(x, z, action[:, j - 1])
        ref = action[:, j]
        u, use = controller.command(x, goal, boxes, kernel, ref, brake[:, j])
        lo, hi, sign = estimate(x, boxes)
        (under, edge), (over, outer) = tips(x, boxes, sign)
        i = controller.index
        span = axis(hi[:, 1] - hi[:, 0], i)
        gap = lo.amin(1).amax(1)
        opening = axis(under.flip(-1), i)
        finger = 108.7 + (x[:, :2] - 111.5) * sign
        room = axis(outer - finger.flip(-1), i)
        width = axis(over - under, i)
        length = axis(edge, i)
        log.append(
            torch.stack(
                [
                    controller.phase,
                    i,
                    controller.time,
                    controller.usage,
                    opening,
                    gap,
                    span,
                    width,
                    length,
                    room,
                    sign[:, 0],
                    sign[:, 1],
                    (u - ref).abs().amax(1),
                ],
                -1,
            )
        )
    out = torch.stack(log, 1).numpy()
    names = (
        "phase",
        "face",
        "elapsed",
        "attempt",
        "opening",
        "gap",
        "span",
        "thickness",
        "edge",
        "remaining",
        "sx",
        "sy",
        "difference",
    )
    state = {name: out[..., k] for k, name in enumerate(names)}
    require(
        np.isfinite(out).all() and np.array_equal(state["phase"] > 0, data["override"]),
        "Override mismatch",
    )
    require(state["difference"].max() < 0.001, "Control mismatch")
    return state


def load_kernel(seed=0):
    return torch.load(f"models/aimed_{seed}.pt", map_location="cpu", weights_only=True)["model"][
        "kernel"
    ]


def group(records, kernel):
    keys = ("actions", "override", "observation", "brake", "geometry", "goal")
    merged = {k: np.concatenate([r[k] for r in records]) for k in keys}
    result = reconstruct(merged, kernel)
    return [
        {k: v[j] for k, v in result.items()}
        for j in np.split(np.arange(len(merged["actions"])), len(records))
    ]
