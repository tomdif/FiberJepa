"""Estimate both endpoints from RGB. No live state, proprioception or goal coordinates."""

from __future__ import annotations

import numpy as np
import torch

from ..evaluate import sha
from .arm import load
from .vision import Reader


class Observer:
    """A visual arm estimate with continuous unwrapping of gripper orientation."""

    def __init__(self, count, seed):
        file = f"models/arm_{seed}.pt"
        self.model = load(file)
        self.reader = Reader(f"models/pose_{seed}.pt", count)
        self.meta = dict(
            arm_sha=sha(file),
            arm_parameters=sum(p.numel() for p in self.model.parameters()),
            goal="RGB",
            arm_training="offline play states",
        )
        self.reset()

    def reset(self):
        self.goal = None
        self.yaw = None

    @torch.inference_mode()
    def read(self, obs):
        if obs.arm is not None or obs.targets is not None:
            raise ValueError("visual tracking only accepts RGB")
        if self.goal is None:
            self.goal = self.reader.decode(obs.goal)[0]
        x = self.model(torch.from_numpy(np.ascontiguousarray(obs.image))[None])[0][0].numpy().copy()
        yaw = float(np.arctan2(x[16], x[15]))
        if self.yaw is not None:
            yaw += np.pi * round((self.yaw - yaw) / np.pi)
        self.yaw = yaw
        x[15:17] = [np.cos(yaw), np.sin(yaw)]
        # The downward gripper links base and wrist yaw. The camera only
        # distinguishes the gripper up to a half-turn.
        x[5] = x[0] + np.pi * 0.5 - yaw
        return x, self.goal
