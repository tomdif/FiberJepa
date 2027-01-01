"""Anchor a changing exposure to a reference image using broad static support.

No environment information, task labels or camera calibration. Only the
current and reference RGB frames enter the estimate. Inputs are never mutated.
"""

import numpy as np


def anchor(current, reference):
    if (
        current.ndim != 3
        or current.shape[-1] != 3
        or current.shape != reference.shape
        or current.dtype != np.uint8
        or reference.dtype != np.uint8
    ):
        raise ValueError("Expected two same-sized RGB frames")
    h, w = current.shape[:2]
    # Sparse sample at corresponding pixel positions, covering the whole field.
    y, x = np.mgrid[0 : h : max(h // 56, 1), 0 : w : max(w // 56, 1)]
    a = current[y, x].astype(np.float32).reshape(-1, 3)
    b = reference[y, x].astype(np.float32).reshape(-1, 3)
    valid = (a > 9) & (a < 247) & (b > 9) & (b < 247)
    count = valid.sum(0)
    reject = dict(used=False, gain=[1.0, 1.0, 1.0], bias=[0.0, 0.0, 0.0])
    if count.min() < max(128, len(a) * 0.12):
        return current, reject
    ratios = b / np.maximum(a, 1)
    gain = np.array([np.median(ratios[valid[:, j], j]) for j in range(3)])
    bias = np.zeros(3)
    # Trim pixel outliers iteratively. A weak zero-offset prior regularizes low contrast.
    for bound in (16.0, 8.0, 5.0):
        residual = b - (a * gain + bias)
        wt = np.maximum(0, 1 - (residual / bound) ** 2) ** 2 * valid
        mass = wt.sum(0)
        if (mass < 0.36 * count).any():
            return current, reject
        xx = (wt * a * a).sum(0)
        xy = (wt * a * b).sum(0)
        sx = (wt * a).sum(0)
        sy = (wt * b).sum(0)
        c = mass * 1.003
        gain = (xy - sx * sy / c) / np.maximum(xx - sx * sx / c, 1.0e-6)
        bias = (sy - gain * sx) / c
    if gain.min() < 0.45 or gain.max() > 2.5 or abs(bias).max() > 24:
        return current, reject
    before = abs(b - a)
    after = abs(b - (a * gain + bias))
    good = valid & (after < 5.0)
    # Require a large, consistent correction across channels and image quadrants.
    if (good.sum(0) < 0.60 * count).any():
        return current, reject
    shift = np.maximum(0, before - after)
    vote = (good & (shift >= 8)).any(1)
    region = (2 * (y >= h / 2) + (x >= w / 2)).ravel()
    if vote.sum() < 0.36 * len(vote) or np.min(np.bincount(region[vote], minlength=4)) < 0.04 * len(vote):
        return current, reject
    if after[valid].mean() > 0.55 * before[valid].mean():
        return current, reject
    fixed = np.clip(np.rint(current * gain.astype(np.float32) + bias.astype(np.float32)), 0, 255).astype(
        np.uint8
    )
    return fixed, dict(used=True, gain=gain.tolist(), bias=bias.tolist())


def change(image, kind):
    """Deterministic stressors. No parameters pass from here to the estimator."""
    if kind == "clean":
        return image
    x = image.astype(np.float32)
    if kind == "exposure":
        y = x * np.array([0.58, 0.78, 0.94], np.float32) + np.array([4.0, 3.0, 1.0], np.float32)
    elif kind == "shadow":
        yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
        light = np.clip((xx / image.shape[1] + 0.32 * yy / image.shape[0] - 0.45) * 4, 0, 1)
        intensity = (0.42 + 0.55 * light).astype(np.float32)
        y = x * intensity[..., None] * np.array([0.94, 1.0, 1.05], np.float32)
    else:
        raise ValueError(kind)
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)
