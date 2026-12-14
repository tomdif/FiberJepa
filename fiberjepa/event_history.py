"""Causal inference with observations at the two boundaries of a known event."""

from __future__ import annotations

import numpy as np

from .switches import parity

METHODS = ("carry", "single", "pair", "first", "last", "wrong", "stale")


def recognize(model, wrist):
    xy = np.asarray(wrist)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected wrist positions at event boundaries")
    return np.linalg.norm(xy[:, None] - model.pose[None, :, :2], axis=2).argmin(1)


def track(model, votes, events, same, method="carry"):
    """Transport past evidence into each new state before combining votes.

    Rows are successive events. Each has an old and a new image. The
    returned pre-event estimate never sees the current after-image.
    The connected runs must include every event. No action is inferred
    from future frames.
    """
    n = len(model.pose)
    z = np.asarray(votes, dtype=np.float64)
    a = np.asarray(events)
    together = np.asarray(same)
    if (
        method not in METHODS
        or not len(z)
        or z.shape != (len(z), 2, n)
        or not np.isfinite(z).all()
        or a.shape != (len(z),)
        or a.dtype.kind not in "iu"
        or not ((a >= 0) & (a < n)).all()
        or together.shape != (len(z) - 1,)
        or together.dtype.kind != "b"
    ):
        raise ValueError("Invalid event stream")
    memory = np.zeros(n)
    raw = []
    for k, (before, after) in enumerate(z):
        reset = k == 0 or not together[k - 1]
        pre = before if reset or method in ("single", "pair") else memory + before
        if method == "first":
            pre = before if reset else memory
        if method == "last" and not reset:
            pre = np.where(before == 0, memory, before)
        action = (int(a[k]) + int(method == "wrong")) % n
        forecast = model.effect(pre, action)
        if method == "first":
            memory = forecast
        elif method == "single":
            memory = after
        elif method == "stale":
            memory = pre + after
        elif method == "last":
            # A simple last-visible cache, with no event estimate.
            memory = np.where(after == 0, pre, after)
        else:
            memory = forecast + after
        raw.append((pre, memory))
    evidence = np.array(raw)
    return parity(evidence < 0, model.inverse), evidence
