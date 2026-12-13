"""Ten actions per new image, with the schedule fixed in the practice study.

Use one Session per episode. Each advance assumes all ten previous moves
were executed. Reset the session if execution was interrupted.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from .accelerated import Captured
from .interval import TRIALS, build
from .shared.policy import Session as Five
from .unified import PARAMETERS

METHOD = "rolling"
PHASES = TRIALS[METHOD].stages


class SparseGraph(Captured):
    """Capture the planner only. Propagate the midpoint and the clock in Ten."""

    def __init__(self, ten):
        self.agent = ten.actor
        self.device = torch.device(self.agent.device)
        if self.device.type != "cuda" or ten.spec != TRIALS[METHOD]:
            raise ValueError("Expected the selected CUDA policy")
        if {"decide", "score"} & vars(self.agent).keys():
            raise ValueError("Expected the registered search")
        self.guided = True
        self.field = self.agent.field
        self.net = self.agent.net
        self.limit = None
        self.allocate()

    @staticmethod
    def clock(t):
        if t < 0 or t % 10:
            raise ValueError("Expected a ten-command boundary")
        # Early feedback switches at 35 and 45. The repeated horizon
        # (90 commands) and visibility probe (25) agree after 450.
        return t if t < 50 else 50 + (t - 50) % 450

    @staticmethod
    def length(t):
        return 5 * PHASES[(t // 10) % len(PHASES)]

    @classmethod
    def carry_count(cls, t):
        return max(0, cls.length(t - 10) - 10) if t else 0


def controller(file, device="cpu", *, accelerate=False):
    """Load the selected ten-action controller on the same Unified weights."""
    model = build(file, str(device), METHOD)
    meta = model.meta
    seed = meta["seed"]
    if (
        meta["parameters"] != PARAMETERS
        or meta["updates"] != 76000
        or meta["prior_spec"]["seed"] != seed
        or meta["calibration"]["seed"] != seed
        or meta["calibration_values"] != 1464
        or f"local_{seed}.pt" not in meta["source"]
        or f"shared_full_{seed}.pt" not in meta["source"]
    ):
        raise ValueError("Expected a released Unified checkpoint")
    if accelerate:
        model.actor = SparseGraph(model)
        model.meta.update(cuda_graph=True)
    return model


class Session:
    """Batch-one cold start with one real RGB observation per ten actions."""

    def __init__(self, agent, goal, actuators):
        if type(actuators) is not int or not 1 <= actuators <= 5:
            raise ValueError("Actuator width must be one to five")
        if getattr(agent, "step", None) != 10:
            raise ValueError("Ten-command policy required")
        self.goal = Five.frame(goal)
        self.history = np.zeros((1, 5, actuators), np.float32)
        self.agent = agent
        self.memory = None

    @torch.inference_mode()
    def advance(self, current):
        obs = SimpleNamespace(
            current=Five.frame(current),
            goal=self.goal,
            history=self.history,
            replan=self.memory is not None,
        )
        plan, state = self.agent.recurrent(obs, [self.memory])
        if (
            plan.shape != (1, 10, self.history.shape[-1])
            or not np.isfinite(plan).all()
            or np.max(np.abs(plan)) > 1.000001
        ):
            raise ValueError("Invalid ten-command plan")
        self.history = plan[:, -5:].copy()
        self.memory = state[0]
        return plan[0].copy()
