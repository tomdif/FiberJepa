"""Retime the approach and lift separately without blending across the grasp.

The fifth actuator is also incremental. Compare direct resampling with a
stronger closing command during compression. The path generator is unchanged.
"""

from __future__ import annotations

import numpy as np

from .control import RULES, Pace, remap

# (commands to grasp, commands after grasp, closure gain, extra dwell)
PHASES = {
    "split6": (6, 6, 1.0, 0),
    "split5": (5, 6, 1.0, 0),
    "clasp6": (6, 6, 1.6, 0),
    "clasp5": (5, 6, 1.8, 0),
    "dwell5": (5, 5, 1.65, 1),
    "dwell4": (4, 6, 2.0, 1),
    "dwell6": (6, 5, 1.6, 1),
    "dwell2": (5, 5, 1.5, 2),
}


def phase_plan(a, settings):
    m, n, gain, t = settings
    if a.ndim != 3 or a.shape[1:] != (20, 5) or m + n + t < 10:
        raise ValueError("Use a full twenty-command plan")
    # Keep saturation on the lift from displacing the grasp location.
    approach = remap(a[:, :10], m)
    lift = remap(a[:, 10:], n)
    rest = np.zeros((len(a), t, 5), dtype=a.dtype)
    rest[..., 4:] = a[:, 9:10, 4:]
    actions = np.concatenate([approach, rest, lift], 1)
    actions[..., 4] = (actions[..., 4] * gain).clip(-1, 1)
    return actions


class Schedule:
    def __init__(self, base, name):
        self.base = base
        self.name = name

    def __call__(self, obs):
        if self.name in RULES:
            return Pace(self.base, self.name)(obs)
        self.base.n = 2 if obs.elapsed_steps == 10 else 4
        u = self.base(obs)
        if obs.elapsed_steps:
            return u
        return phase_plan(u, PHASES[self.name])
