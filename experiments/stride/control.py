"""Test the pace of a fixed visual policy, including movement along the same path."""

from __future__ import annotations

import numpy as np

# All first moves use the same model. The robot receives a new image after
# every ten commands. Each entry is (forecast blocks, output commands).
RULES = {
    "original": ((4, 20), (4, 20), (4, 20)),
    "short": ((3, 15), (3, 15), (4, 20)),
    "rush": ((2, 10), (2, 10), (4, 20)),
    "count": ((4, 20), (2, 10), (4, 20)),
    "count3": ((3, 15), (2, 10), (4, 20)),
    "speed16": ((4, 16), (2, 10), (4, 20)),
    "speed14": ((4, 14), (2, 10), (4, 20)),
    "speed12": ((4, 12), (2, 10), (4, 20)),
}


def remap(a, n):
    """Interpolate cumulative motion and preserve each interval's displacement.

    The fifth channel is a gripper command, sampled along the clock. On the
    remaining axes redistribute clipped motion to steps that still have room.
    Unreachable endpoint displacements are projected onto the box first.
    """
    if len(a.shape) != 3 or a.shape[2] != 5 or n <= 0:
        raise ValueError("Expected batched 5-axis control sequences")
    if n == a.shape[1]:
        return a.copy()
    b, l, _ = a.shape
    time = np.linspace(0, l, n + 1)
    ix = np.minimum(time.astype(int), l - 1)
    frac = (time - ix)[None, :, None]
    integral = np.concatenate([np.zeros((b, 1, 4)), a[..., :4].cumsum(1, dtype=float)], 1)
    path = integral[:, ix] + a[:, ix, :4] * frac
    u = np.diff(path, axis=1)
    target = integral[:, -1:, :].clip(-n, n)
    lo, hi = -1 - u.max(1, keepdims=True), 1 - u.min(1, keepdims=True)
    for _ in range(24):
        mid = (lo + hi) * 0.5
        gap = (u + mid).clip(-1, 1).sum(1, keepdims=True) < target
        lo, hi = np.where(gap, mid, lo), np.where(gap, hi, mid)
    pick = np.floor((time[:-1] + time[1:]) * 0.5).astype(int)
    return np.concatenate([(u + (lo + hi) * 0.5).clip(-1, 1), a[:, pick, 4:]], 2).astype(a.dtype)


class Pace:
    def __init__(self, base, name):
        self.base = base
        self.name = name
        self.meta = {**base.meta, "pace": name}

    def __call__(self, obs):
        k = obs.elapsed_steps // 10
        blocks, n = RULES[self.name][k]
        self.base.n = blocks
        path = self.base(obs)
        return remap(path, n)
