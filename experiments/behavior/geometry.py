"""Robot-relative observations from the head camera, without scene coordinates."""

from __future__ import annotations

import numpy as np

from .response import forward


def depth_points(ys, xs, d, pose):
    # The camera's forward axis is -Z and image rows run opposite its +Y axis.
    p, r = pose
    rays = np.column_stack(((xs - 359.5) / 306.0, (359.5 - ys) / 306.0, -np.ones_like(xs)))
    return p + (rays * d[:, None]) @ r.T


def project(points, pose):
    p, r = pose
    cam = (points - p) @ r
    return cam[:, :2] * np.array([306.0, -306.0]) / (-cam[:, 2:]) + 359.5


def head_pose(state, model):
    return forward(state[53:56], model["head"])


def red_pixels(rgb):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    return (r > 90) & (r > 2 * g + 28) & (r > 2 * b + 22)
