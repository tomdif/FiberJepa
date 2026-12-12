"""A tabletop radio detector. All dimensions come from the public training RGB-D.

The radio is assumed upright on the original coffee table. This hand-designed
observation model is specific to one task. It cannot localize arbitrary objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import depth_points, red_pixels


def left(v):
    return np.array([-v[1], v[0]])


@dataclass
class Radio:
    center: np.ndarray
    normal: np.ndarray
    size: np.ndarray
    count: int
    evidence: np.ndarray

    @property
    def button(self):
        return np.r_[self.center + 0.061 * self.normal + 0.043 * left(self.normal), 0.523]


def handle(points):
    """Find the dominant long, flat, red patch at handle height."""
    p = points[(points[:, 2] > 0.646) & (points[:, 2] < 0.658), :2]
    if len(p) < 8:
        return
    p = p[np.linalg.norm(p - np.median(p, 0), axis=1) < 0.156]
    if len(p) < 8:
        return
    _, basis = np.linalg.eigh(np.cov(p.T))
    length_axis = basis[:, 1]
    across = left(length_axis)
    basis = np.stack((length_axis, across), 1)
    limits = np.percentile(p @ basis, [0.6, 99.4], axis=0)
    size = limits[1] - limits[0]
    if not (0.045 < size[0] < 0.245 and 0.003 < size[1] < 0.085):
        return
    return basis @ limits.mean(0), across, size, len(p)


def evidence(p, rgb, center, normal, eye):
    """Compare the red center of the black speaker to the rear antenna."""
    d = p[:, :2] - center
    u, v, z = d @ left(normal), d @ normal, p[:, 2]
    red = red_pixels(rgb.reshape(1, -1, 3))[0]
    dark = rgb.max(1) < 112
    r = np.hypot(u - 0.043, z - 0.523)
    face = (v > 0.042) & (v < 0.088)
    back = (v < -0.065) & (v > -0.115)
    marker = np.sum(face & (r < 0.015) & red)
    # A red center alone could be the rear panel. The speaker has a
    # black cone, a white rim and almost no red inside its rim.
    speaker = np.sum(face & (r < 0.062) & (r > 0.049) & (rgb.min(1) > 112))
    marker -= 0.4 * np.sum(face & (r < 0.045) & (r > 0.020) & red)
    antenna = np.sum(back & (z > 0.498) & (z < 0.548) & dark & (np.abs(u) < 0.10))
    return np.array([marker, speaker, antenna, normal @ (eye - center)])


def locate(rgb, depth, pose):
    rgb = rgb[:, :, :3]
    depth = depth.reshape(720, 720)
    if rgb.shape != (720, 720, 3):
        raise ValueError("This detector needs the full resolution 720 x 720 RGB-D wrapper")
    y, x = np.nonzero(red_pixels(rgb) & (depth > 0.14) & (depth < 5.0))
    if len(x) < 18:
        return
    p = depth_points(y, x, depth[y, x], pose)
    fit = handle(p)
    if fit is None:
        return
    center, across, size, count = fit
    near = (
        (np.linalg.norm(p[:, :2] - center, axis=1) < 0.175) & (p[:, 2] < 0.67) & (p[:, 2] > 0.402)
    )
    if near.sum() < max(18, count):
        return
    # Inspect a patch including the black and white interior of the object.
    x1, x2 = max(x[near].min() - 5, 0), min(x[near].max() + 6, 720)
    y1, y2 = max(y[near].min() - 5, 0), min(y[near].max() + 6, 720)
    ys, xs = np.mgrid[y1:y2, x1:x2].reshape(2, -1)
    valid = (depth[ys, xs] > 0.14) & (depth[ys, xs] < 5)
    ys, xs = ys[valid], xs[valid]
    p = depth_points(ys, xs, depth[ys, xs], pose)
    looks = np.array([across, -across])
    features = np.array([evidence(p, rgb[ys, xs], center, n, pose[0][:2]) for n in looks])
    score = features[:, :3] @ np.array([1, 0.5, 0.8])
    if np.max(score) < 2:
        score = -features[:, 3]
    which = int(np.argmax(score))
    return Radio(center, looks[which], size, count, features[[which, 1 - which]])
