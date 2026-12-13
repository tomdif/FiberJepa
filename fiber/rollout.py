"""Combined control with a continued local dynamics fit and an unchanged search."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import MethodType

import torch

from . import placement, response, retry, swept, uncertainty
from .combined import PARAMETERS, Session
from .interval import Ten
from .spans import OPTIONS

__all__ = ["controller", "Session", "PARAMETERS"]
NAME = "Fiber-JEPA Unified with continued contact training"


def build(file, device, interval, *, calibrate):
    """Rebuild the exact planning schedule and read the additional training record."""
    if type(interval) is not int or interval not in (5, 10):
        raise ValueError("Expect five or ten moves per observation")
    path = Path(file)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    info = obj.get("rollout_spec", {})
    if (
        obj.get("steps") != 62096
        or obj.get("stages", {}).get("rollout") != 4096
        or info.get("seed") != obj.get("seed")
        or info.get("parameters") != 102500
        or info.get("updates") != 4096
        or obj["prior_spec"].get("intervention", {}).get("mode") != "hindsight"
    ):
        raise ValueError("Expected a completed contact training run")
    policy = (
        retry.build(path, str(device), "widen")
        if interval == 5
        else Ten(path, str(device), OPTIONS["long25"])
    )
    placement.install(policy, "wide")
    actor = getattr(policy, "actor", policy)
    actor.risk = uncertainty.TRIALS["pose"]
    actor.signs = torch.tensor(uncertainty.SIGNS, dtype=torch.float32, device=device)
    actor.refine = MethodType(uncertainty.refine, actor)
    policy.meta.update(
        uncertainty=dict(**asdict(actor.risk), paths=uncertainty.KEEP, checks=uncertainty.REPEATS)
    )
    swept.install(policy, "half")
    meta = policy.meta
    if (
        meta["updates"] != 80096
        or meta["parameters"] != PARAMETERS
        or meta["forecasts"] != 641
        or meta["calibration_values"] != 1464
        or meta["calibration"]["seed"] != meta["seed"]
        or meta["prior_spec"]["seed"] != meta["seed"]
    ):
        raise ValueError("Mismatched training fits")
    policy.meta.update(model=NAME, rollout_spec=info)
    return response.wrap(policy, "outgoing") if calibrate else policy


def controller(file, device="cpu", *, interval=5, accelerate=False):
    """Use the same combined search with response calibration on every task."""
    model = build(file, device, interval, calibrate=True)
    if accelerate:
        from .combined_graph import capture

        return capture(model)
    return model
