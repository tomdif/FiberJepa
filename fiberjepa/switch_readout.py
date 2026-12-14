"""Reliability-aware observations and incomplete plans in binary action coordinates."""

from __future__ import annotations

import numpy as np

from .switch_vision import plan
from .switches import parity


def primary(x, margin=50):
    """Abstain on grey, cyan and any pixel without a dominant red or blue."""
    x = np.asarray(x)
    if x.ndim == 0 or x.shape[-1] != 3 or x.dtype != np.uint8 or not 0 < margin <= 255:
        raise ValueError("Expected RGB bytes and a positive margin")
    r, g, b = np.moveaxis(x.astype(np.int16), -1, 0)
    return (r - np.maximum(g, b) >= margin).astype(np.float32) - (
        b - np.maximum(g, r) >= margin
    ).astype(np.float32)


def votes(sensor, images):
    shape = tuple(sensor.shape)
    x = np.asarray(images)
    if x.ndim < len(shape) or x.shape[-len(shape) :] != shape:
        raise ValueError("Unexpected sensor shape")
    selected = x.reshape(*x.shape[: -len(shape)], -1, 3)[..., sensor.index, :]
    return primary(selected) @ sensor.readout


def uncertainty(sensor, evidence):
    """Which press coordinates can vary over all completions of the unseen lights?

    Each unseen light can independently toggle its row of the binary inverse.
    A coordinate is certain exactly when every such row is zero there.
    This conditional statement assumes the visible signs and effects are correct.
    """
    x = np.asarray(evidence)
    if not x.ndim or x.shape[-1] != len(sensor.inverse) or not np.isfinite(x).all():
        raise ValueError("Invalid evidence")
    return ((x == 0).astype(np.float64) @ sensor.inverse) > 0


def common_actions(left, right, x, y, order):
    """One possible plan, its fixed required actions, and whether it is unique."""
    candidate = plan(
        parity(np.asarray(x) < 0, left.inverse), parity(np.asarray(y) < 0, right.inverse), order
    )
    uncertain = uncertainty(left, x) | uncertainty(right, y)[..., order]
    return candidate, candidate & ~uncertain, ~uncertain.any(-1)
