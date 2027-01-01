"""Control on a visual circle when a scalar joint may have several turns.
Try two lifts of a visual target. Use the first part of the second command
block to correct the first arrival, then begin translation by one turn.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import omni_v12_pfi_elbow as integral
from . import omni_v12_pfi_second as evaluator
from .omni_v12_cache import file_digest
from .omni_v12_elbow import one, turn


def ramp(total, n):
    # A short plateau produces displacement, followed by passive settling.
    t = np.arange(n)
    w = np.minimum(t + 1, n - t).clip(max=2) / 2.0
    return np.clip(total[None, :] * w[:, None] / w.sum(), -1, 1)


class Winding:
    def __init__(self, coefficient, variant):
        self.gain = coefficient
        self.inv = np.linalg.inv(coefficient)
        self.variant = variant

    def reset(self, goal):
        self.goal = one(goal)
        self.block = 0

    def decide(self, x):
        z = one(x)
        if self.block == 0:
            self.home = z
            self.first = self.goal.copy()
            if self.variant != "absolute":
                self.first[0] = z[0] + turn(self.goal[0] - z[0])
            initial = self.first[0] - z[0]
            self.second = self.first.copy()
            self.second[0] -= np.copysign(2 * np.pi, initial)
        else:
            z[0] += 2 * np.pi * round((self.expected - z[0]) / (2 * np.pi))
        delta = self.first - z
        out = np.zeros((25, 2))
        if self.block == 0:
            out[:] = integral.pulse(delta @ self.inv)
        elif self.block == 1:
            # Use the image for a short settling correction. Do not force
            # another full revolution if the first command was badly limited.
            t = 15 if self.variant == "delayed" else 12
            if np.max(np.abs(delta)) > 1.3:
                out[:] = integral.pulse(delta @ self.inv)
                self.second = self.first
            else:
                out[:6] = ramp(delta @ self.inv, 6)
                magnitude = 2.30 if t == 12 else 1.80
                shift = np.array([np.copysign(magnitude, self.second[0] - self.first[0]), 0.0])
                out[t:] = ramp(shift @ self.inv, 25 - t)
        elif self.block == 2:
            out[:] = integral.pulse((self.second - z) @ self.inv)
        else:
            out[:] = integral.pulse((self.second - z) @ self.inv)
        self.expected = z[0] + (out.sum(0) @ self.gain)[0]
        self.block += 1
        return out.astype(np.float32)


def select(task, method, fit):
    assert task == "reacher"
    template, meta = integral.load(fit, "fixed")
    return Winding(np.linalg.inv(template.inv), method), dict(
        base=meta, source=file_digest(Path(__file__)), driver=file_digest(Path(integral.__file__))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["winding", "delayed", "absolute"], required=True)
    p.add_argument("--fit", type=int, default=3072)
    p.add_argument("--hi", type=int, default=10)
    p.add_argument("--settings", nargs="+", default=["cross", "off", "p10", "far", "p3"])
    a = p.parse_args()
    with patch.object(evaluator, "select", select):
        evaluator.run("reacher", a.fit, a.method, a.settings, 1, a.hi)
