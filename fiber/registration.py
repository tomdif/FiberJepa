"""Use a visible quadrilateral to stabilize the image coordinates of one stream.

A scene can lack such a reference. In that case the caller's RGB remains
unchanged. No scene label or calibration file is available to the detector.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from .contour.board import SIGNS, SIZE, estimate, project

MIN_SHIFT = 2.0
REFERENCE = {"input": "first goal image", "min_corner_motion_px": MIN_SHIFT, "side": SIZE}


def grid(image):
    """Estimate an inverse pixel map only for a visible, displaced square."""
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("A reference frame must be RGB uint8")
    if image.shape[:2] != (SIZE, SIZE):
        return None
    h, ok = estimate(image)
    if not ok:
        return None
    corners = project(h, SIGNS)
    movement = np.linalg.norm(corners - SIGNS, axis=1).max() * SIZE / 2
    if movement < MIN_SHIFT or np.abs(corners).max() > 1.05:
        return None
    t = (np.arange(SIZE) + 0.5) * 2 / SIZE - 1
    square = np.stack(np.meshgrid(t, t), axis=-1)
    return ((project(h, square) + 1) * (SIZE / 2) - 0.5).astype(np.float32)


def transform(rgb, mapping):
    """Avoid any resampling, including rounding, on unregistered inputs."""
    if mapping is None:
        return rgb
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("Camera format changed during a registered stream")
    import cv2

    return cv2.remap(rgb, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class RegisteredState(NamedTuple):
    mapping: np.ndarray | None
    inner: object


class Registered:
    """Reuse a single goal-derived map per sequence, including in mixed batches."""

    def __init__(self, policy):
        self.policy = policy
        self.step = policy.step
        self.device = policy.device
        self.meta = dict(policy.meta, registration=dict(REFERENCE))

    def recurrent(self, obs, memory):
        n = len(memory)
        if (
            not n
            or any(len(a) != n for a in (obs.current, obs.goal, obs.history))
            or any((m is not None) != bool(obs.replan) for m in memory)
        ):
            raise ValueError("Mixed stream starts or incomplete batch")
        if obs.replan:
            maps = [m.mapping for m in memory]
            inner = [m.inner for m in memory]
        else:
            maps = [grid(im) for im in obs.goal]
            inner = memory
        incoming = obs
        if any(h is not None for h in maps):

            def apply(batch):
                return np.stack([transform(im, h) for im, h in zip(batch, maps, strict=True)])

            incoming = SimpleNamespace(
                current=apply(obs.current),
                goal=apply(obs.goal),
                history=obs.history,
                replan=obs.replan,
            )
        commands, state = self.policy.recurrent(incoming, inner)
        return commands, [RegisteredState(h, m) for h, m in zip(maps, state, strict=True)]
