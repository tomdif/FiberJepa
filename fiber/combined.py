"""Unified control with learned proposals, pose checks and online response estimation.

A stream starts at rest with one target image. The model uses the same
weights and settings across tasks. Camera interval and actuator width are
properties of the interface. No task, horizon or reward flags are inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import response, secants, sparse, swept, unified
from .uncertainty import build

PARAMETERS = unified.PARAMETERS
SEARCH = "ordinary"


def _assemble(file, device, interval, choice, *, calibrate=True, accelerate=False):
    """Build the full controller or a fixed search ablation for experiments."""
    if type(interval) is not int or interval not in (5, 10):
        raise ValueError("Expect five or ten commands per real observation")
    if choice not in secants.TRIALS:
        raise ValueError("Unknown correction rule")
    policy = build(Path(file), str(device), interval, "pose")
    swept.install(policy, "half")
    secants.install(policy, choice)
    meta = policy.meta
    seed = meta["seed"]
    if (
        meta["parameters"] != PARAMETERS
        or meta["forecasts"] != 641
        or meta["updates"] != 76000
        or meta["prior_spec"]["seed"] != seed
        or meta["prior_spec"]["steps"] != 18000
        or meta["calibration"]["seed"] != seed
        or meta["calibration_values"] != 1464
        or f"local_{seed}.pt" not in meta["source"]
        or f"shared_full_{seed}.pt" not in meta["source"]
    ):
        raise ValueError("Incomplete or mismatched Unified fit")
    result = response.wrap(policy, "outgoing" if calibrate else "original")
    if accelerate:
        from .combined_graph import capture

        result = capture(result)
    return result


def controller(file, device="cpu", *, interval=5, accelerate=False):
    """Load a matching fit. Each new session starts without response history."""
    model = _assemble(file, device, interval, SEARCH, accelerate=accelerate)
    if model.meta["prior_spec"].get("intervention", {}).get("mode") != "hindsight":
        raise ValueError("Expected a complete Unified checkpoint with hindsight proposals")
    model.meta.update(model="Fiber-JEPA Unified with response calibration")
    return model


class Session:
    """One sequence of RGB observations with memory kept inside this session.

    Construct a new session after every reset. Apply all returned commands
    before passing the next real image. The estimator uses past requests
    and images, including when the response to the request is unknown.
    """

    def __init__(self, model, goal, actuators):
        if type(actuators) is not int or not 1 <= actuators <= 5:
            raise ValueError("Expected one to five simulated actuators")
        self.interval = getattr(model, "step", None)
        if self.interval not in (5, 10):
            raise ValueError("Unsupported observation interval")
        self.actuators = actuators
        api = unified.Session if self.interval == 5 else sparse.Session
        self._stream = api(model, goal, actuators)

    def advance(self, current):
        """Return the next interval of bounded float32 commands for this stream."""
        u = self._stream.advance(current)
        if (
            u.shape != (self.interval, self.actuators)
            or u.dtype != np.float32
            or not np.isfinite(u).all()
            or np.abs(u).max() > 1.000001
        ):
            raise ValueError("Invalid command block")
        return u
