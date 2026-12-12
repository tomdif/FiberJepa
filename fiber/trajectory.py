"""Open-loop trajectory diagnostics for 36 seven-component action increments.

No camera images, checkpoints or external packages beyond NumPy are needed to
recompute these scores from the archived trajectories. Distances are in metres.
"""

from __future__ import annotations

import numpy as np


def straight(plans):
    """Preserve the predicted translation endpoint. Replace only path shape."""
    result = np.array(plans, copy=True)
    if (
        result.ndim != 3
        or result.shape[1:] != (36, 7)
        or result.dtype.kind != "f"
        or not np.isfinite(result).all()
    ):
        raise ValueError("Expected finite, real-valued plans of shape [N,36,7]")
    result[:, :, :3] = result[:, :, :3].mean(1, dtype=np.float64, keepdims=True)
    return result


def gated(plans, probability):
    """Retain all cases, predicting no action for movement scores below 0.5."""
    p = np.asarray(probability)
    if p.shape != (len(plans),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected one probability per window")
    out = np.array(plans, copy=True)
    out[p < 0.5] = 0
    return out


def metrics(a, b):
    """Vectorize the authors' discrete Frechet DP over examples only."""

    if (
        a.ndim != 3
        or a.shape[1:] != (36, 7)
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected paired [N,36,7] finite increment sequences")

    def paths(q):
        return np.pad(np.cumsum(q[..., :3].astype(float), axis=1), ((0, 0), (1, 0), (0, 0)))

    x, y = paths(a), paths(b)
    cost = np.linalg.norm(x[:, :, None, :] - y[:, None, :, :], axis=-1)
    n = x.shape[1]
    dp = np.empty_like(cost)
    dp[:, 0] = np.maximum.accumulate(cost[:, 0], axis=1)
    dp[:, :, 0] = np.maximum.accumulate(cost[:, :, 0], axis=1)
    for i in range(1, n):
        for j in range(1, n):
            dp[:, i, j] = np.maximum(
                cost[:, i, j],
                np.minimum(np.minimum(dp[:, i - 1, j - 1], dp[:, i - 1, j]), dp[:, i, j - 1]),
            )
    val = dp[:, -1, -1]
    floor = np.linalg.norm(y, axis=-1).max(1)
    skill = np.where(floor > 1e-9, (floor - val) / np.maximum(floor, 1e-9), np.nan)
    err = np.abs(a.sum(1) - b.sum(1))
    return dict(
        skill=skill,
        frechet=val,
        floor=floor,
        end_l1=err[:, :3].sum(1),
        end_rot_l1=err[:, 3:6].sum(1),
        end_grip_l1=err[:, 6],
        l1_action=np.abs(a - b).sum((1, 2)),
    )


def groups(stats, idx):
    results = {}
    for k, name in [(0, "uniform"), (1, "grasp"), (4, "curated")]:
        keep = idx[:, 2] == k
        if not keep.any():
            continue
        defined = np.isfinite(stats["skill"][keep])
        result = {
            w: float(np.nanmean(v[keep])) if np.isfinite(v[keep]).any() else None
            for w, v in stats.items()
        }
        total_floor = stats["floor"][keep].sum()
        result.update(
            n=int(keep.sum()),
            n_defined=int(np.isfinite(stats["skill"][keep]).sum()),
            median=float(np.nanmedian(stats["skill"][keep])) if defined.any() else None,
            normalized=float(1.0 - stats["frechet"][keep].sum() / total_floor)
            if total_floor > 0
            else None,
            positive=int((stats["skill"][keep] > 0).sum()),
        )
        results[name] = result
    return results
