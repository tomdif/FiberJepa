"""Faster transport or a different contact depth in simulation.

A small shoulder offset can change which part of an object is captured.
A dwell-weighted clock removes slow-motion sections during the loaded phase.
All trajectories respect the released per-command arm velocity constraint.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .omni_v12_piper_govern import JOINTS, Bounded, govern
from .omni_v12_piper_grid import key
from .omni_v12_piper_phase import anchors

ARMS = ["both", "brisk", "short", "below", "above", "deep", "shallow"]


def revised(y, mode):
    _, close, closed, opening, _, _ = anchors(y)
    if mode == "both":
        return y.copy()
    x = y.copy()
    if mode in ("brisk", "short"):
        # Leave time to build pressure before accelerating. Bound the
        # local speed profile by the fastest joint along the original arc.
        l = closed + 75
        r = opening - 25
        if r - l < 60:
            return x
        seg = x[l : r + 1]
        dist = np.max(abs(np.diff(seg[:, JOINTS], axis=0)), axis=1)
        speed = 0.90 * 0.28 / 50
        dt = np.maximum(dist / speed, 0.58 if mode == "brisk" else 0.33)
        u = np.arange(len(dt))
        dt = np.maximum(dt, 1.0 - np.minimum(u, len(dt) - 1 - u) / 50.0)
        dt = np.maximum(dt, gaussian_filter1d(dt, 13)).clip(max=1.0)
        t = np.r_[0, np.cumsum(dt)]
        times = np.linspace(0, t[-1], int(np.ceil(t[-1])) + 1)
        if len(times) >= len(seg):
            return x
        fast = np.stack([np.interp(times, t, z) for z in seg.T], axis=1)
        x = np.concatenate([y[:l], fast, y[r + 1 :]])
        assert np.array_equal(x[:l], y[:l]) and np.array_equal(x[-1], y[-1])
    else:
        # Vary the contact point along the vertical arc of the shoulder.
        # The last tilt joint cancels part of the associated angular change.
        k = 7 * int(np.ptp(y[:, 13]) > np.ptp(y[:, 6]))
        a = {"below": 0.035, "above": -0.035, "deep": 0.070, "shallow": -0.070}[mode]
        t = np.arange(len(y))
        r = np.clip(np.minimum((t - close + 180) / 180, (closed + 315 - t) / 240), 0.0, 1.0)
        shift = a * r * r * (3.0 - 2.0 * r)
        x[:, k + 1] += shift
        x[:, k + 4] -= 0.62 * shift
    result = govern(x)
    assert np.array_equal(result[[0, -1]], y[[0, -1]]) or abs(result[[0, -1]] - y[[0, -1]]).max() < 1.0e-6
    return result


class Rapid(Bounded):
    def choose(self, state, mode):
        seq, info = super().choose(state, "both")
        plan = revised(seq, mode)
        info.update(
            original=key(seq),
            saved=len(seq) - len(plan),
            max_step=float(abs(np.diff(plan[:, JOINTS], axis=0)).max()),
            anchors=anchors(plan).tolist(),
        )
        return plan, info
