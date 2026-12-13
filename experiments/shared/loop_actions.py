"""Resample recorded controls and add an independent, bounded exit."""

import numpy as np


def retime(source, steps):
    """Resample cumulative control and clip to the original actuator limits."""
    b, n, d = source.shape
    cumulative = np.zeros((b, n + 1, d))
    cumulative[:, 1:] = source.cumsum(1, dtype=float)
    t = np.linspace(0, n, steps + 1)
    lo = np.minimum(t.astype(int), n - 1)
    out = cumulative[:, lo] + (t - lo)[None, :, None] * (cumulative[:, lo + 1] - cumulative[:, lo])
    return np.clip(np.diff(out, axis=1), -1, 1)


def extend(src, steps, tail, offset, bend):
    """Add a straight or bowed exit. Misses and collisions are retained."""
    prefix = retime(src, steps - tail)
    goal = prefix.sum(1) * offset[:, None]
    # Positive and negative transverse changes, with a smooth cumulative profile.
    perp = np.stack((-goal[:, 1], goal[:, 0]), axis=1)
    perpendicular = perp / np.linalg.norm(perp, axis=1, keepdims=True).clip(0.01)
    t = np.linspace(0, 1, tail + 1)[None, :, None]
    exit_path = (
        -t * goal[:, None] + np.sin(np.pi * t) * bend[:, None, None] * perpendicular[:, None]
    )
    end = np.diff(exit_path, axis=1).clip(-1, 1)
    return np.concatenate([prefix, end], axis=1).astype("<f4")
