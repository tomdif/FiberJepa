"""Suppress thin bridges between a tabletop marking and a colored surface.

Only images go into this filter. The downstream observer, weights, action
cadence and high-level transport planner are unchanged.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import cameras, sight


def cut(images, n):
    """Break narrow connections in components too wide to be one cube top.

    A five-pixel opening removes a narrow stripe even at an angle.
    Small connected regions are passed through untouched. Pixels we reject
    are set to black, which is not a cube top in this calibration.
    """
    if (
        images.shape != (len(cameras.ANGLES), cameras.SIDE, cameras.SIDE, 3)
        or images.dtype != np.uint8
    ):
        raise ValueError("Expected calibrated RGB scans")
    labels, _ = sight.classify(images, n)
    output = images.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for a, img in zip(labels, output, strict=True):
        if not a.any():
            continue
        mask = (a != 0).astype(np.uint8)
        _, components, sizes, _ = cv2.connectedComponentsWithStats(mask)
        long = sizes[:, 2:4].max(axis=1) > 48
        long[0] = False
        if long.any():
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            img[(opened == 0) & long[components]] = 0
    return output


def measure(images, n, memory=None):
    return sight.detect(cut(images, n), n, memory)
