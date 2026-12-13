"""Stress test for tucked, extended L shapes. This is a conditional distribution.

Generate the two outward arms next to perpendicular walls, a uniform fingertip
start and an ordinary random goal. Keep the original physics and success rule.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from experiments.replication.design import COUNT, Body, dimensions, generate, pose
from experiments.transfer.design import ANGLE, POSITION, planar, wrap
from experiments.transfer.records import require

PILOT = 1611173
GROUPS = 8
END = 80
CAPS = (25, 30, 35, 40, 50, 60, 70, END)


def sample(rng, body):
    # In this local frame the horizontal bar lies along the top of the board.
    # Place the vertical bar toward the left or right according to its offset.
    angle = rng.uniform(-4.0, 4.0) * np.pi / 180.0
    tilt = planar(body.corners - body.com, angle)
    gap = rng.uniform(3, 16, size=2)
    center = (7 + gap) - tilt.min(0)
    if body.offset > 0:
        center[0] = 504 - gap[0] - tilt[:, 0].max()
    rot = rng.integers(4) * np.pi / 2
    center = planar(center - 255.5, rot) + 255.5
    q = np.r_[center, (angle + rot) % (2 * np.pi)]
    require(body.valid_pose(q), "Corner placement")
    while True:
        finger = rng.uniform(22, 489, size=2)
        if body.valid_pusher(finger, q):
            break
    while True:
        goal = pose(rng, body)
        d = goal[2:] - q
        if np.linalg.norm(d[:2]) >= 2 * POSITION or abs(wrap(d[2])) >= 2 * ANGLE:
            return np.r_[finger, q], goal


def suite(seed=PILOT, pairs=GROUPS, exclude=()):
    """Use cameras independent of body dimensions and contact placements."""
    settings, _ = generate(seed + 12001, pairs)
    rng = np.random.default_rng(seed)
    sizes = [a for a in dimensions() if a[0] >= 96 and a[1] <= 40 and a[2] <= 48 and a[3] >= 70]
    observed = set(exclude)
    tasks = []
    for s in settings:
        while True:
            w, h, v, d = sizes[rng.integers(len(sizes))]
            spread = (w - v) // 2
            offset = int(rng.choice([-1, 1]) * rng.integers(spread, spread + v - 13))
            body = Body(w, h, v, d, offset)
            if body not in observed:
                observed.add(body)
                break
        s["body"] = asdict(body)
        tasks.append([sample(rng, body) for _ in range(COUNT)])
    return settings, np.asarray(tasks, dtype="<f4")


def clearance(body, poses):
    """Largest wall-free depth on the four outside tips, for diagnosis only."""
    corners = planar(body.corners, poses[..., None, 2]) + poses[..., None, :2]
    gap = np.minimum(corners - 7, 504 - corners).min(-2)
    return gap.max(-1)
