"""Use only the span of predictions made under unordered motor interventions."""

from __future__ import annotations

import numpy as np

from .compass_metrics import dot


def project(gram, motors, start=0, width=2):
    """Project onto the leading action axes using an 8x8 dual eigensystem per scene."""
    g = np.asarray(gram, np.float64)
    if (
        motors.ndim != 2
        or motors.shape[1] != g.shape[-1]
        or start < 0
        or width < 1
        or start + width >= len(motors)
    ):
        raise ValueError("Invalid subspace")
    centered = motors - motors.mean(0)
    cov = dot(centered, g, centered)
    evals, evecs = np.linalg.eigh(cov)
    values = evals[..., ::-1][..., start : start + width]
    if np.any(values <= 1.0e-12 * evals[..., -1:]):
        raise ValueError("Insufficient support")
    axes = evecs[..., ::-1][..., start : start + width] / np.sqrt(values[..., None, :])
    coords = (g @ centered.T) @ axes
    return coords @ coords.swapaxes(-1, -2), values.sum(-1) / evals.sum(-1)
