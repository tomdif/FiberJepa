"""Direct prediction and optional endpoint correction with fully shared weights."""

from __future__ import annotations

import torch

from fiber.neural import NeuralFiber

from .interface import Adapter, sha256

# Score schedules separately during development. A run uses a single schedule
# chosen before the first image is seen and shared across all four environments.
SCHEDULES = {
    "standard": (25, (5, 5), 2),
    "unprojected": (25, (5, 5), 0),
    "feedback": (5, (5, 4, 3, 2, 1, 5, 4, 3, 2, 1), 2),
    "receding": (5, (5,) * 10, 2),
    "short": (5, (3, 2, 1, 2, 1, 3, 2, 1, 2, 1), 2),
    "bare": (5, (5, 4, 3, 2, 1, 5, 4, 3, 2, 1), 0),
}


class Predictor:
    def __init__(self, path, device, setting, *, smoke=False):
        step, self.blocks, self.iters = SCHEDULES[setting]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not smoke and (ck["small"] is not None or ck["steps"] != ck["step"] + 1):
            raise ValueError("Use a completed fit")
        self.step = step
        self.net = NeuralFiber(**ck["config"])
        self.net.load_state_dict(ck["model"], strict=True)
        self.net.eval().to(device)
        size = sum(p.numel() for p in self.net.parameters())
        if size != ck["parameters"] or self.net.na != 5:
            raise ValueError("Wrong architecture")
        self.meta = dict(
            model="Shared NeuralFiber",
            ckpt=sha256(path),
            parameters=size,
            seed=ck["seed"],
            variant=ck["variant"],
            updates=ck["step"] + 1,
            schedule=setting,
            blocks=list(self.blocks),
            iterations=self.iters,
            strength=0.6,
        )

    def __call__(self, x, goal, past, elapsed):
        horizon = self.blocks[elapsed // self.step]
        return self.net.policy(x, goal, past, horizon, 0.6, self.iters)


def make(path, device, setting, smoke=False):
    planner = Predictor(path, device, setting, smoke=smoke)
    return Adapter(planner, device, planner.step)
