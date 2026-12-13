"""Public controller for the shared, demonstration-only Fiber-JEPA checkpoint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .passage import Passage, Search
from .tracker import load

PARAMETERS = 3_008_653
PRIMARY = Search(
    bends=16,
    via=16,
    approach=80,
    again=12,
    correct=1.0,
    rescue=True,
    persistence=3.0,
    after=45,
    stalled=True,
    feedback=1.2,
    start=35,
)


def controller(file, device="cpu"):
    """Load one weight file for all environments. No environment ID is accepted."""
    net, info = load(Path(file))
    if sum(p.numel() for p in net.parameters()) != PARAMETERS or info["updates"] != 58_000:
        raise ValueError("Expected the released shared architecture")
    if (
        f"local_{info['seed']}.pt" not in info["source"]
        or f"shared_full_{info['seed']}.pt" not in info["source"]
    ):
        raise ValueError("Expected the primary fit")
    return Passage(net, str(device), PRIMARY, info)


class Session:
    """Handle the history for one roll-out with an explicit five-command cadence.

    Create a fresh session at each reset. Call advance before acting and again
    after executing a whole block. If the actuator changed the requested
    controls, provide the five values actually applied at the next call.
    """

    def __init__(self, agent, goal, actuators, *, past=None):
        if not isinstance(actuators, int) or not 1 <= actuators <= 5:
            raise ValueError("Provide the actuator count in [1,5]")
        if getattr(agent, "step", None) != 5:
            raise ValueError("Five-command agent required")
        self.agent = agent
        self.width = actuators
        self.goal = self.frame(goal)
        self.memory = None
        self.history = (
            self.commands(past) if past is not None else np.zeros((1, 5, actuators), np.float32)
        )

    @staticmethod
    def frame(image):
        a = np.asarray(image)
        if a.ndim != 3 or a.dtype != np.uint8 or a.shape[-1] != 3 or min(a.shape[:2]) == 0:
            raise ValueError("Expected one H x W x 3 uint8 RGB image")
        return a[None].copy()

    def commands(self, actions):
        a = np.asarray(actions, dtype=np.float32)
        if a.shape != (5, self.width) or not np.isfinite(a).all():
            raise ValueError("Expected five finite commands of the configured width")
        return a[None].copy()

    @torch.inference_mode()
    def advance(self, current, *, executed=None):
        if executed is not None and self.memory is None:
            raise ValueError("Pass initial commands with past when starting the session")
        obs = SimpleNamespace(
            current=self.frame(current),
            goal=self.goal,
            history=self.history if executed is None else self.commands(executed),
            replan=self.memory is not None,
        )
        plan, state = self.agent.recurrent(obs, [self.memory])
        block = plan[0, :5].copy()
        self.history = self.commands(block)
        self.memory = state[0]
        return block
