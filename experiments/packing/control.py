"""Expose only the official state observation and per-object XYZ goals to the planner."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fiber.multi.grip import load
from fiber.multi.policy import ObjectFiber, metric, wrap

from .protocol import check, digest

MODES = ("fiber", "linear", "affine", "state")


def verify(path):
    spec = json.loads(Path("benchmarks/artifacts/multi-models.json").read_text())
    h = spec["files"][path]["sha256"]
    check(digest(path) == h, "Motion weights changed")
    return h


class Observation:
    """Compatibility adapter for the historical high-level rule."""

    @staticmethod
    def decode(x, empty):
        b = x[19:].reshape(-1, 9)
        return metric(b[:, :3]), np.arctan2(b[:, 8], b[:, 7]), np.zeros(len(b)), None


class Feedback(ObjectFiber):
    """Historical policy with a state reader in place of its image reader."""

    def __init__(self, n, mode="fiber"):
        check(mode in MODES, "Unknown response model")
        self.count = n
        self.visual = None
        self.mode = mode if mode != "state" else "fiber"
        self.method = mode
        self.reader = Observation()
        self.rounds = 3
        path = "models/state_grip_0.pt" if mode == "state" else "models/grip_0.pt"
        if mode == "affine":
            path = "models/palm_affine.npz"
        self.weight_sha = verify(path)
        if mode == "affine":
            with np.load(path) as d:
                self.coef = d["coef"]
            self.inv = np.linalg.inv(self.coef[:4])
            self.size = self.coef.size
        else:
            self.net = load(path)
            self.inv = torch.linalg.inv(self.net.kernel)
            self.size = sum(v.numel() for v in self.net.parameters()) if mode != "linear" else 16
        self.reset()

    def reset(self):
        super().reset()
        self.last_pose = None
        self.previous = np.zeros(5, np.float64)

    def __call__(self, x, goal):
        if not self.i:
            self.goal = metric(goal)
        arm = x[:19].astype(np.float32)
        result = self.control(arm, *self.targets(SimpleNamespace(image=x), arm))
        self.i += 1
        self.duration += 1
        return result

    def control(self, arm, t, yaw, fingers, speed):
        if self.method != "affine":
            return super().control(arm, t, yaw, fingers, speed)
        # Same 100-coefficient fit and command caps as the paired image comparison.
        cur = math.atan2(arm[16], arm[15])
        cap = np.array([0.202, 0.202, 0.184, 0.081]) * speed
        desired = np.r_[10 * (t - metric(arm[12:15])), wrap(yaw - cur)]
        want = np.clip(0.82 * desired, -cap, cap)
        prev = self.last_pose
        vel = (
            np.zeros(4)
            if prev is None
            else np.r_[
                arm[12:15] - prev[12:15],
                np.arctan2(
                    arm[16] * prev[15] - arm[15] * prev[16], arm[15] * prev[15] + arm[16] * prev[16]
                ),
            ]
        )
        lag = np.r_[fingers, arm[6:12], arm[15:19], vel, self.previous, 1.0]
        u = ((want - lag @ self.coef[4:]) @ self.inv).clip(-1.0, 1.0)
        self.last_pose = arm.copy()
        self.previous = np.r_[u, fingers].astype(np.float32)
        return self.previous
