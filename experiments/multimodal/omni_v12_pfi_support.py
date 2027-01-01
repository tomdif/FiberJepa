"""Estimate the command needed to keep a carried object from falling.
Use the replay return loops to initialize support. A second variant infers
the remaining error over a full control interval, only during continuous
closure. A fixed-gain feedback term is bounded to avoid windup.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import omni_v12_pfi_carry as carry
from . import omni_v12_pfi_sustain as runner
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import OUT, SEEDS

ROOT = OUT.parent / "support"
ARMS = ["balance", "adapt"]


def residual(sent, before, now, slope, drift):
    # A constant position offset in the embedding cancels in the difference.
    observed = np.array(now - before, dtype=float)
    observed[:2] += observed[2] * slope
    return (sent[:, :3].sum(0) - observed) / len(sent) - drift


class Support:
    def __init__(self, agent, mode):
        self.agent = agent
        self.mode = mode

    def reset(self, goal):
        self.agent.reset(goal)
        self.error = np.zeros(3)
        self.record = None

    @torch.inference_mode()
    def decide(self, rgb):
        a = self.agent
        est = a.net.project(a.encode(rgb))[0].numpy()
        w, b = est[:3], est[3:6].copy()
        closed = (est[6] > 0.1 or b[2] > 2.1) and np.linalg.norm(b - w) < 2
        if not closed:
            b[2] = 0
        if self.mode == "adapt" and closed and self.record is not None:
            old, u = self.record
            obs = residual(u, old, b, a.slope, a.drift)
            self.error = 0.4 * self.error + 0.6 * np.clip(obs, -0.035, 0.035)
        elif not closed:
            self.error[:] = 0
        move = carry.chart(w, b, a.target, closed, a.slope, a.drift)
        # Replace only the appended rest commands. All translations, jaw
        # timing and the approach path stay fixed in the balance control.
        hold = np.isclose(move[:, 4], 0.54)
        move[hold, :3] = a.drift
        if self.mode == "adapt" and closed:
            move[:, :3] = np.clip(move[:, :3] + self.error, -1, 1)
        self.record = (b, move.copy()) if closed else None
        return move


def spec():
    plan, offsets = runner.spec()
    plan.update(
        source=file_digest(Path(__file__)),
        reference=file_digest(runner.ROOT / "plan.json"),
        arms=ARMS,
        primary="Exploratory support correction on the previously examined sustained goal cases. Compare to repaint.",
    )
    ROOT.mkdir(exist_ok=True)
    f = ROOT / "plan.json"
    if f.exists():
        assert read(f) == plan
    else:
        save_json(f, plan)
    return plan, offsets


def select(arm, fit):
    a, w = runner.pairs.make("cube", "repaint", fit)
    return Support(a, arm), dict(
        **w, support=file_digest(Path(__file__)), runner=file_digest(Path(runner.__file__))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS + ["lock"], required=True)
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    a = p.parse_args()
    s = spec()
    if a.arm != "lock":
        with (
            patch.object(runner, "actor", select),
            patch.object(runner, "ROOT", ROOT),
            patch.object(runner, "spec", lambda: s),
        ):
            runner.run(**vars(a))
