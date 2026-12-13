"""Matched timing and vision controls for the reserve evaluation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .phase import Schedule
from .sources import require, source

METHODS = (
    "original",
    "count3",
    "split5",
    "clasp5",
    "dwell4",
    "no_project",
    "aligned",
    "inverse",
    "same_image",
    "fixed",
)
PRIMARY = "clasp5"


def weights(arm, seed):
    fit = arm if arm in ("aligned", "inverse") else "neural"
    return f"models/{fit}_cube_{seed}.pt"


class SameImage:
    """Remove the goal image while preserving visual feedback on the current state."""

    def __init__(self, policy):
        self.policy = policy

    def __call__(self, obs):
        return self.policy(replace(obs, goal=obs.current.copy()))


class Fixed:
    """Same sequence for every evaluation case. It never reads camera values."""

    def __init__(self, commands):
        require(commands.shape == (30, 5), "Open-loop shape")
        self.commands = commands

    def __call__(self, obs):
        behavior = self.commands[obs.elapsed_steps : obs.elapsed_steps + 10]
        return np.broadcast_to(behavior, (len(obs.current), 10, 5)).copy()


@torch.inference_mode()
def average(policy):
    from fiber.hbench import Feedback

    # Only calibration RGB frames, with the same zero history as at evaluation.
    # Do not read the development successes or truncate at observed termination.
    raw = source("dev")

    def view(k):
        return np.stack([v["pixels"][k].permute(1, 2, 0).numpy() for v in raw["data"]])

    hist = np.zeros((len(raw["data"]), 5, 5), dtype=np.float32)
    cmd = policy(Feedback(view(0), view(-1), hist, False, None, None, 0))
    average = cmd.mean(0, dtype=np.float64).astype(np.float32)
    # Repeat only the mean final vertical and closing commands after the
    # prototype ends. Do not keep translating or turning without feedback.
    a = np.zeros((30, 5), dtype=np.float32)
    a[: len(average)] = average
    a[len(average) :, 2::2] = average[-1, 2::2]
    return Fixed(a)


def create(arm, seed, device):
    from fiber.neural import NeuralPolicy

    require(arm in METHODS, "Unknown pacing rule")
    iters = 0 if arm in ("aligned", "inverse", "no_project") else 2
    name = arm if arm in METHODS[:5] else PRIMARY
    policy = Schedule(NeuralPolicy(weights(arm, seed), device, n=4, iters=iters), name)
    if arm == "same_image":
        return SameImage(policy)
    if arm == "fixed":
        return average(policy)
    return policy
