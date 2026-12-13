"""Estimate the local tabletop edge from robot-relative depth points.

The height is specific to this demonstration task. Geometry is a visual
estimate used to choose a stance in the simulator. It has no safety role.
"""

from __future__ import annotations

import numpy as np

from .geometry import depth_points


def tabletop(depth, pose, target):
    ys, xs = np.mgrid[2:720:5, 2:720:5].reshape(2, -1)
    d = depth.reshape(720, 720)[ys, xs]
    ok = (d > 0.14) & (d < 3.0)
    cloud = depth_points(ys[ok], xs[ok], d[ok], pose)
    mask = (np.abs(cloud[:, 2] - 0.409) < 0.008) & (
        np.linalg.norm(cloud[:, :2] - target, axis=1) < 1.80
    )
    top = cloud[mask, :2]
    if len(top) < 90:
        return None
    return top


def border(top):
    """Estimate the nearest stable patch of tabletop in the horizontal plane."""
    if top is None:
        return 3.0, np.array([1.0, 0.0])
    radii = np.linalg.norm(top, axis=-1)
    d = float(np.quantile(radii, 0.004))
    n = np.mean(top[(radii >= d - 0.018) & (radii < d + 0.031)], axis=0)
    return d, n / max(np.linalg.norm(n), 0.01)


def limit(velocity, gap, inward, minimum=0.434):
    """Slow only motion toward the observed edge during a sidestep."""
    bound = np.clip(2.4 * (gap - minimum), -0.08, 0.32)
    return velocity - max(float(velocity @ inward) - bound, 0.0) * inward


def orbit(top, target, normal):
    """Compare left and right stances around a button facing away.

    Score the predicted reach and clearance at successive azimuths. A
    strong preference for the shorter turn avoids needless full circles.
    """
    if top is None:
        return 1 if normal[1] >= 0 else -1
    angles = np.linspace(0.30, 1.45, 7)
    theta = np.r_[-angles, angles]
    forward = np.column_stack((np.cos(theta), -np.sin(theta)))
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    facing = forward @ normal
    y = left @ normal
    radius = np.linspace(0.60, 0.92, 9)
    stance = target - radius[None, :, None] * forward[:, None]
    # Subsample the cloud at most once to keep this computation bounded.
    pts = top[:: max(1, len(top) // 1800)]
    clearance = np.sqrt(np.sum((pts[None, None] - stance[:, :, None]) ** 2, axis=-1))
    gap = np.quantile(clearance, 0.004, axis=2)
    reach = radius + 0.061 * facing[:, None] - 0.043 * y[:, None]
    cost = (
        13 * np.maximum(0.47 - gap, 0)
        + 9 * np.maximum(reach - 0.80, 0)
        + 2.5 * np.maximum(facing[:, None] - 0.61, 0)
        + np.abs(theta[:, None]) * 0.3
        + 0.10 * np.abs(radius - 0.69)
    )
    return 1 if theta[np.argmin(cost.min(axis=1))] >= 0 else -1
