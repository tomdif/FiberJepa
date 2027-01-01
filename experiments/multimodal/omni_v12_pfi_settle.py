"""Use JEPA's learned lag to estimate the final resting phase.

Rotate the actuator early in a block so the last image has less hidden
momentum. A matched control drops the learned correction. No observations
are inserted between the 25-command boundaries.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import omni_v12_pfi_phase as phase
from .omni_v12_cache import file_digest
from .omni_v12_pfi_split import SEEDS
from .omni_v12_pfi_winding import ramp


def kick(delay, filter_bank, rate):
    return np.einsum("ka,kad->d", delay[::-1][: len(filter_bank)], filter_bank) * rate


def early(total):
    # Keep time in reserve for passive deceleration.
    u = np.zeros((25, 2))
    for i, x in enumerate(total):
        n = int(np.clip(np.ceil(abs(x)) + 1, 6, 25))
        u[:n, i] = np.clip(x / n, -1, 1)
    return u


class Rest:
    def __init__(self, actor, mode):
        self.agent = actor
        self.model = mode
        self.bank = actor.net.filter.detach().numpy()
        self.rate = np.diag(actor.gain)

    def reset(self, g):
        self.agent.reset(g)
        self.tail = np.zeros(2)

    def decide(self, x):
        a = self.agent
        if a.block == 0:
            u = a.decide(x)
        else:
            z = a.encode(x)
            z[0] += 2 * np.pi * round((a.expected - z[0]) / (2 * np.pi))
            estimate = z + self.tail
            if a.block == 1:
                correction = a.first - estimate
                if np.max(abs(correction)) > 1.35:
                    u = early(correction @ a.inv)
                    a.second = a.first
                else:
                    u = np.zeros((25, 2))
                    u[:6] = ramp(correction @ a.inv, 6)
                    start = {"settle": 6, "settle8": 8, "settle4": 4, "buffer": 6}[self.model]
                    u[start:, 0] = np.sign(a.second[0] - a.first[0])
            else:
                if self.model != "buffer" and a.block == 3:
                    estimate = z
                u = early((a.second - estimate) @ a.inv)
            a.expected = estimate[0] + (u.sum(0) @ a.gain)[0]
            a.block += 1
        self.tail = kick(u, self.bank, self.rate) if self.model != "early" else np.zeros(2)
        return u.astype(np.float32)


def select(task, method, fit):
    a, w = phase.select(task, "harmonic", fit)
    return Rest(a, method), dict(**w, wrapper=file_digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    p.add_argument("--method", choices=["settle", "settle8", "settle4", "buffer"], required=True)
    p.add_argument("--settings", nargs="+", default=["cross"])
    p.add_argument("--hi", type=int, default=2)
    a = p.parse_args()
    with patch.object(phase.evaluation, "select", select):
        phase.evaluation.run("reacher", a.fit, a.method, a.settings, 1, a.hi)
