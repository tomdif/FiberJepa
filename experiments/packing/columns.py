"""Project a noisy request onto complete vertical columns with observed foundations."""

from __future__ import annotations

import numpy as np


def project(goal, edge=0.04):
    """Preserve horizontal foundations and infer the other levels in height order.

    Assumes one axis-aligned, uniform size and gravity along the third axis.
    A request farther than one block width from every foundation is left
    unchanged. In particular, no level is identified by its color or index.
    """
    q = np.asarray(goal)
    if (
        q.ndim != 2
        or q.shape[1] != 3
        or not np.issubdtype(q.dtype, np.floating)
        or not np.isfinite(q).all()
        or not 0 < edge < np.inf
    ):
        raise ValueError("Expected finite floating positions and block size")
    base = np.flatnonzero(q[:, 2] < edge)
    changed = q.copy()
    if not len(base):
        return changed
    delta = np.linalg.norm(q[:, None, :2] - q[None, base, :2], axis=2)
    closest = base[delta.argmin(1)]
    valid = (delta.min(1) < edge) & (q[:, 2] >= edge)
    for i in base:
        above = np.flatnonzero((closest == i) & valid)
        if not len(above):
            continue
        levels = above[np.argsort(q[above, 2], kind="stable")]
        targets = (np.arange(len(levels)) + 1.5) * edge
        # Level order is informative even when the measured vertical
        # separations are physically inconsistent. Reject ties.
        if (np.diff(q[levels, 2]) <= 0).any():
            continue
        changed[i, 2] = edge * 0.5
        changed[levels, :2] = q[i, :2]
        changed[levels, 2] = targets
    return changed


def scaled(goal):
    old = goal * 0.1
    new = project(old)
    return np.where(old == new, goal, new * 10)


def controller():
    from .transport import Transport

    class Column(Transport):
        def __call__(self, x, goal):
            return super().__call__(x, scaled(goal) if not self.i else goal)

    return Column
