"""Three ways to turn a contact-conditioned JEPA into a 25-step policy.
Use only current RGB at the decision times and a goal RGB. The analytic
controller assumes the known axes of translation and gripper closure.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import omni_v12_pfi_second as evaluator
from . import omni_v12_pfi_tether as learner
from .omni_v12_cache import file_digest
from .omni_v12_cycle import read
from .omni_v12_pfi_plans import DirectOpen
from .omni_v12_pfi_split import OUT, SEEDS


def segment(delta, length, grip, slope, bias):
    if length == 0:
        return np.empty((0, 5))
    out = np.zeros((length, 5))
    out[:, :3] = np.asarray(delta) / length
    out[:, :2] += out[:, 2:3] * slope
    out[:, :3] += bias
    out[:, 4] = grip
    return np.clip(out, -1, 1)


def size(delta, speed):
    return int(np.ceil(np.max(np.abs(delta)) / speed))


def chart(w, b, goal, held, slope, drift):
    commands = []

    def move(delta, length, grip, load=1):
        commands.append(segment(delta, length, grip, slope, drift * load))

    zero = np.zeros(3)
    if not held:
        # First get the jaws centered over the inferred stationary block.
        height = max(3.5, w[2])
        if np.linalg.norm(w[:2] - b[:2]) > 1.5 and w[2] < 3:
            move([0, 0, height - w[2]], max(3, size([height - w[2]], 0.82)), -0.45)
            w = w.copy()
            w[2] = height
        target = np.r_[b[:2], min(w[2], 3.3)]
        move(target - w, size(target - w, 0.86), -0.35)
        move([0, 0, -target[2] - 0.36], max(2, size(target[2] + 0.36, 0.78)), -0.28)
        move(zero, 5, 0.63, 0.2)
        b = np.r_[b[:2], 0.0]
    else:
        move(zero, 1, 0.59, 0.35)
    # Accelerate vertically only as needed, translating in the same segment.
    delta = goal - b
    if delta[2] > 1.8 and b[2] < 1.0:
        move([0, 0, 1.1], 2, 0.56)
        delta[2] -= 1.1
    length = max(1, size(delta, 0.83))
    move(delta, length, 0.56)
    move(zero, 25, 0.54, 0.22)
    return np.vstack(commands)[:25].astype(np.float32)


class Carry(DirectOpen):
    def __init__(self, tether, cfg, variant):
        super().__init__(tether.actor, "cpu")
        self.net = tether
        self.drift = np.array(cfg["drift"])
        self.slope = np.array(cfg["slope"])
        self.variant = variant

    @torch.inference_mode()
    def reset(self, goal):
        super().reset(goal)
        self.target = self.net.project(self.goal)[0].numpy()[3:6]
        self.turn = 0

    @torch.inference_mode()
    def decide(self, rgb):
        z = self.encode(rgb)
        estimate = self.net.project(z)[0].numpy()
        w = estimate[:3]
        b = estimate[3:6].copy()
        closed = (estimate[6] > 0.1 or b[2] > 2.1) and np.linalg.norm(b - w) < 2
        if not closed:
            b[2] = 0.0
        analytic = chart(w, b, self.target, closed, self.slope, self.drift)
        # Direct action imitation composes five latent rollouts. The hybrid
        # uses it only for approach or an ordinary short translation.
        nn = super().decide(rgb)
        method = self.variant
        if method == "carry":
            use = False
        elif method == "couple":
            use = self.turn == 0 and not closed and np.linalg.norm(w[:2] - b[:2]) < 4
        elif method == "remedy":
            use = self.turn == 0
        elif method == "next":
            use = True
        else:
            raise ValueError(method)
        self.turn += 1
        path = nn if use else analytic
        self.prev = path[-3:].copy()
        return path


def select(task, method, fit):
    assert task == "cube"
    folder = OUT / task / f"tether_{fit}"
    done = read(folder / "done.json")
    assert done["sha"] == file_digest(folder / "model.pt") and done["plan"] == file_digest(
        folder / "run.json"
    )
    s = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    assert s["meta"] == read(folder / "run.json") and s["meta"]["seed"] == fit
    assert s["meta"]["source"] == file_digest(Path(learner.__file__))
    m = learner.Tether(s["cfg"])
    m.load_state_dict(s["state"])
    agent = Carry(m.eval().to(memory_format=torch.channels_last), s["meta"]["physics"], method)
    return agent, dict(**done, policy=file_digest(Path(__file__)), trainer=s["meta"]["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["carry", "couple", "remedy", "next"], required=True)
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    p.add_argument("--lo", type=int, default=1)
    p.add_argument("--hi", type=int, default=10)
    p.add_argument("--settings", nargs="+", default=["cross", "p10", "off", "p3", "far"])
    a = p.parse_args()
    with patch.object(evaluator, "select", select):
        evaluator.run("cube", a.fit, a.method, a.settings, a.lo, a.hi)
