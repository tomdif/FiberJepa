"""One image controller for all four training domains and new visual layouts.

Use one Session per episode. Supply ordinary RGB images and the number of
simulated actuators. No task identifier, geometry or stop time is required.
"""

from __future__ import annotations

from pathlib import Path

from .retry import build
from .shared.policy import Session

__all__ = ["PARAMETERS", "Session", "controller"]
PARAMETERS = 3_588_993


def controller(file, device="cpu", *, accelerate=False):
    """Load a complete fit. Set accelerate=True for serial batch-one CUDA inference."""
    agent = build(Path(file), str(device), "widen")
    meta = agent.meta
    seed = meta["seed"]
    if (
        meta["parameters"] != PARAMETERS
        or meta["updates"] != 76_000
        or meta["prior_spec"]["steps"] != 18_000
        or meta["prior_spec"]["seed"] != seed
        or meta["calibration"]["seed"] != seed
        or meta["calibration_values"] != 1_464
        or f"local_{seed}.pt" not in meta["source"]
        or f"shared_full_{seed}.pt" not in meta["source"]
    ):
        raise ValueError("Expected a complete matched Unified checkpoint")
    meta.update(model="Fiber-JEPA Unified")
    if accelerate:
        from .accelerated import Captured

        return Captured(agent)
    return agent
