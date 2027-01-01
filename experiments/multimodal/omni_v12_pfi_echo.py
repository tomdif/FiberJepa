"""Revisit the last goal under residual momentum. No extra observations.

The inherited first 85 actions are identical. After the final pulse, slowly
sweep back through likely residual phase error. Include reversed and one-axis
controls. The family was inspired by development failure replays. No simulator
signals or evaluation data are loaded by these policies.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import omni_v12_pfi_phase as phase
from .omni_v12_cache import file_digest
from .omni_v12_pfi_split import SEEDS


def revisit(u, mode):
    assert u.shape == (25, 2)
    if np.any(u[10:] != 0):
        return u
    z = u.sum(0)
    # Small corrections: only take a second pass when the previous arm
    # movement was substantial. The scan is slow compared with the impulse.
    if abs(z[0]) < 0.60:
        return u
    pivot = -z[0] * 0.8
    # Coupling cases: the elbow can trail the shoulder, be near rest or
    # move with it. Compare a decoupled return and a reverse-direction check.
    turn = {
        "echo": [pivot, 0.30 * pivot],
        "solo": [pivot, 0.0],
        "reverse": [-pivot, -0.30 * pivot],
        "lagged": [pivot, 0.20 * z[1]],
    }[mode]
    x = u.copy()
    x[10:] = np.clip(np.array(turn) / 15, -0.26, 0.26)
    return x


class Echo:
    def __init__(self, agent, mode):
        self.agent = agent
        self.mode = mode

    def reset(self, g):
        self.agent.reset(g)

    def decide(self, x):
        u = self.agent.decide(x)
        if self.agent.block == 4:
            return revisit(u, self.mode)
        return u


def select(task, method, fit):
    a, w = phase.select(task, "harmonic", fit)
    return Echo(a, method), dict(**w, wrapper=file_digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    p.add_argument("--method", choices=["echo", "solo", "reverse", "lagged"], required=True)
    p.add_argument("--settings", nargs="+", default=["cross"])
    p.add_argument("--hi", type=int, default=2)
    a = p.parse_args()
    with patch.object(phase.evaluation, "select", select):
        phase.evaluation.run("reacher", a.fit, a.method, a.settings, 1, a.hi)
