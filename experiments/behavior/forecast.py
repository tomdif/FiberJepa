"""Short-horizon R1Pro action prediction and projection, NumPy inference.

This is an arm model. It does not predict the task reward, object dynamics or
the effect of contacts on an unsupported radio. The latent is the link geometry
identified from demonstration poses, with trigonometric joint coordinates.
"""

from __future__ import annotations

import numpy as np

from .response import forward

ARMS = ("left", "right")


def observe(s, arm):
    start = 3 if arm == "left" else 28
    return np.concatenate((s[..., 53:56], s[..., start : start + 7]), axis=-1)


def commanded(u, arm):
    start = 7 if arm == "left" else 15
    return np.concatenate((u[..., 3:6], u[..., start : start + 7]), axis=-1)


def coefficients(gain, steps):
    """Endpoint map for a unit-gain actuator with first-order lag."""
    if steps < 1:
        raise ValueError("Expected a positive action horizon")
    return gain * (1 - gain) ** np.arange(steps - 1, -1, -1)[:, None]


def project_paths(commands, reference, gain):
    """Keep the reference endpoint in the actuator model before nonlinear correction."""
    h = coefficients(gain, commands.shape[-2])
    error = ((commands - reference) * h).sum(axis=-2, keepdims=True)
    return commands - h * (error / np.sum(h * h, axis=0))


def response(q, u, gain):
    out = np.empty_like(u, dtype=float)
    for t in range(u.shape[-2]):
        q = q + gain * (u[..., t, :] - q)
        out[..., t, :] = q
    return out


def features(q, u, y):
    """Use only current or previous commands for each predicted time."""
    init = np.broadcast_to(q, y[..., 0, :].shape)[..., None, :]
    before = np.concatenate((init, y[..., :-1, :]), axis=-2)
    prev = np.concatenate((init, u[..., :-1, :]), axis=-2)
    prev2 = np.concatenate((init, prev[..., :-1, :]), axis=-2)
    h = np.concatenate([u - before, u - prev, prev - prev2], axis=-1)
    return np.concatenate((np.sin(y), np.cos(y), np.clip(80 * h, -3, 3)), axis=-1)


def estimate(q, u, weights, arm, residual=True):
    y = response(q, u, weights[f"{arm}_gain"])
    if residual:
        v = features(q, u, y).astype(np.float32)
        for i in range(3):
            v = v @ weights[f"{arm}_W{i}"] + weights[f"{arm}_b{i}"]
            if i < 2:
                v = np.tanh(v)
        y = y + 0.01 * v
    return y


def encode(q, geometry):
    p, r = forward(q, geometry)
    return np.concatenate(
        (p, (r * 0.08).reshape(*q.shape[:-1], 9), 0.05 * np.sin(q), 0.05 * np.cos(q)), axis=-1
    )
