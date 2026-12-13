"""A fixed camera change for a pair of images and all subsequent observations.

Native pixels are projected to a complete tilted square on white. The camera
values are available to the renderer and offline checks only.
"""

from __future__ import annotations

import numpy as np

from .transcript import check

SIDE = 224
RADIUS = SIDE / 2
SEED = 90413357


def draw(k, j, i, *, pilot=False):
    """Positive and negative tilt are balanced within each motion class."""
    rng = np.random.default_rng([SEED + int(pilot), k, j, i])
    return dict(
        tilt=(1 - 2 * (i % 2)) * int(rng.integers(12000, 28001)),
        size=int(rng.integers(850, 921)),
        shift=rng.integers(-20, 21, 2).tolist(),
        depth=rng.integers(-14, 15, 2).tolist(),
    )


def matrix(spec):
    """Forward projection from normalized native to normalized camera coordinates."""
    theta = np.deg2rad(spec["tilt"] * 0.001)
    c, s = np.cos(theta), np.sin(theta)
    linear = np.array([[c, -s], [s, c]]) * (spec["size"] * 0.001 / (abs(c) + abs(s)))
    H = np.eye(3)
    H[:2, :2] = linear
    H[:2, 2] = np.asarray(spec["shift"]) / (10 * RADIUS)
    H[2, :2] = np.asarray(spec["depth"]) * 0.001
    corners = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]]) @ H.T
    check(
        np.min(corners[:, 2]) > 0 and np.max(np.abs(corners[:, :2] / corners[:, 2:])) < 1,
        "Cropped board",
    )
    return H


class Camera:
    def __init__(self, spec):
        H = np.linalg.inv(matrix(spec))
        t = (np.arange(SIDE) + 0.5) / RADIUS - 1
        x, y = np.meshgrid(t, t)
        native = np.stack((x, y, np.ones_like(x)), -1) @ H.T
        xy = (1 + native[:, :, :2] / native[:, :, 2:]) * RADIUS - 0.5
        self.map = (np.rint(xy * 32) / 32).astype(np.float32)

    def __call__(self, rgb):
        import cv2

        check(rgb.shape == (SIDE, SIDE, 3) and rgb.dtype == np.uint8, "Camera input")
        return cv2.remap(
            rgb,
            self.map,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
