"""Calibrate an RGB pair from independent interlaced samples.

A conserved scene can change under a whole-frame exposure adjustment or
spatially smooth illumination. Predict log gain from a subset of pixels and
require agreement on other pixels distributed across the field. Neither the
simulated perturbation nor the environment is an input to the estimator.
"""

import cv2
import numpy as np

from . import omni_v12_light_anchor as previous

change = previous.change


def sample(x, y, sy, sx):
    a = x[sy, sx].astype(np.float32)
    b = y[sy, sx].astype(np.float32)
    return a, b


def global_fit(a, b):
    a = a.reshape(-1, 3)
    b = b.reshape(-1, 3)
    valid = (a > 7) & (b > 7)
    if valid.sum(0).min() < len(a) * 0.1:
        return
    g = np.array([np.median((b[mask, k] / a[mask, k])) for k, mask in enumerate(valid.T)])
    c = np.zeros(3, np.float32)
    for rad in (12, 6, 4):
        w = np.maximum(1 - ((a * g + c - b) / rad) ** 2, 0) ** 2 * valid
        mass = w.sum(0)
        if (mass < valid.sum(0) * 0.30).any():
            return
        x, y = (a * w).sum(0) / mass, (b * w).sum(0) / mass
        cov = ((a - x) * (b - y) * w).sum(0) / mass
        var = ((a - x) ** 2 * w).sum(0) / mass
        g = np.where(var > 12, cov / np.maximum(var, 1), y / np.maximum(x, 1))
        c = y - g * x
    if g.min() >= 1 / 3 and g.max() <= 3 and abs(c).max() <= 24:
        return g, c


def surface(a, b):
    # A tile votes only if most of its pixels support one log correction.
    log = np.log2((b + 1) / (a + 1))
    valid = (a > 7) & (b > 7)

    def tiles(u):
        return u.reshape(8, 8, 8, 8, 3).transpose(0, 2, 1, 3, 4).reshape(8, 8, 64, 3)

    values = tiles(log)
    good = tiles(valid)
    mass = good.sum(2)
    ordered = np.sort(np.where(good, values, 10.0), axis=2)
    center = np.take_along_axis(ordered, (mass // 2)[:, :, None, :], axis=2)
    keep = good & (abs(values - center) < 0.15)
    support = keep.sum(2)
    ok = (mass >= 10) & (support >= mass * 0.58)
    if ok.sum((0, 1)).min() < 18:
        return
    levels = (values * keep).sum(2) / np.maximum(1, support)
    values = np.where(ok, levels, 0).astype(np.float32)
    weights = ok.astype(np.float32)

    def smooth(x):
        return cv2.GaussianBlur(x, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)

    # Fill unsupported regions without copying local colors from the goal.
    for _ in range(3):
        s = smooth(weights)
        extended = smooth(values * weights) / np.maximum(s, 0.001)
        values = np.where(ok, values, extended)
        weights = np.where(ok, 1.0, np.minimum(s * 2, 1.0)).astype(np.float32)
    values = 0.8 * values + 0.2 * smooth(values)
    return np.clip(values, -1.6, 1.6)


def validate(u, a, b):
    informative = (a > 7) & (b > 7)
    if informative.sum() < 0.25 * a.size:
        return False
    change = abs(np.log2((np.maximum(0, u) + 1) / (a + 1)))
    residual = abs(u - b)
    good = informative & (residual <= np.maximum(6.0, 0.09 * b))
    substantial = (good & (change >= 0.5) & (abs(u - a) >= 8)).any(2)
    if substantial.mean() < 0.22 or good.sum() < informative.sum() * 0.63:
        return False
    if (
        np.array([z.any() for z in np.split(substantial, 4, axis=0)]).sum() < 2
        or np.array([z.any() for z in np.split(substantial, 4, axis=1)]).sum() < 2
    ):
        return False
    old = abs(a - b).mean()
    return bool(residual.mean() < 0.61 * old)


def anchor(current, reference):
    if (
        current.shape != reference.shape
        or current.ndim != 3
        or current.shape[2] != 3
        or current.dtype != np.uint8
        or reference.dtype != np.uint8
    ):
        raise ValueError("Expected two same-sized RGB frames")
    reject = dict(used=False, mode="identity")
    h, w = current.shape[:2]
    if min(h, w) < 80:
        return current, reject
    # Disjoint grid samples even when the images are 112 by 112.
    yi = np.arange(64) * h // 64
    xi = np.arange(64) * w // 64
    a, b = sample(current, reference, yi[:, None], xi)
    vy = np.setdiff1d(np.arange(h), yi)
    vx = np.setdiff1d(np.arange(w), xi)
    va, vb = sample(
        current, reference, vy[np.arange(40) * len(vy) // 40, None], vx[np.arange(40) * len(vx) // 40]
    )
    if (abs(np.log2((vb + 1) / (va + 1))) > 0.35).any(2).mean() < 0.2:
        return current, reject
    global_result = global_fit(a, b)
    if global_result is not None:
        g, c = global_result
        if validate(va * g + c, va, vb):
            out = np.rint(current * g + c).clip(0, 255).astype(np.uint8)
            return out, dict(used=True, mode="global", gain=g.tolist(), bias=c.tolist())
    field = surface(a, b)
    if field is None:
        return current, reject
    gain = np.exp2(cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR))
    v = gain[vy[np.arange(40) * len(vy) // 40, None], vx[np.arange(40) * len(vx) // 40]]
    if not validate(va * v, va, vb):
        return current, reject
    out = np.rint(current * gain).clip(0, 255).astype(np.uint8)
    return out, dict(used=True, mode="local", minimum=float(gain.min()), maximum=float(gain.max()))
