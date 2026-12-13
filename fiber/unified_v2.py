"""Fiber-JEPA Unified v2. One checkpoint, two image intervals and no task switch."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import MethodType

import torch

from . import adaptation, duration, placement, retry, swept, uncertainty
from .combined import PARAMETERS, Session
from .interval import Ten
from .registration import Registered
from .spans import OPTIONS

__all__ = ["Session", "PARAMETERS", "controller"]
NAME = "Fiber-JEPA Unified v2"
CONTACT = "restart_extra"
PROPOSAL = "finish"
UPDATES = 80_096


def validate(obj):
    """Reject fits that omit an update, mix seeds or lack their deployment recipe."""
    fit = obj.get("seed")
    spec = obj.get("v2_spec", {})
    local = obj.get("rollout_spec", {})
    paths = obj.get("prior_spec", {})
    if (
        type(fit) is not int
        or spec.get("version") != 2
        or spec.get("seed") != fit
        or spec.get("estimator") not in adaptation.TRIALS
        or spec.get("duration") != duration.CONDITION
        or spec.get("contact") != CONTACT
        or spec.get("proposal") != PROPOSAL
        or obj.get("steps") != 62_096
        or obj.get("step") != 62_095
        or obj.get("stages")
        != {"primary": 32000, "attention": 6000, "motion": 20000, "rollout": 4096}
        or local.get("mode") != CONTACT
        or local.get("seed") != fit
        or local.get("updates") != 4096
        or local.get("parameters") != 102500
        or paths.get("seed") != fit
        or paths.get("steps") != 18000
        or paths.get("intervention", {}).get("mode") != PROPOSAL
        or obj.get("calibration", {}).get("seed") != fit
        or f"local_{fit}.pt" not in obj.get("source", "")
        or f"shared_full_{fit}.pt" not in obj.get("source", "")
    ):
        raise ValueError("Expected a complete Unified v2 checkpoint from one fit")
    return spec


def _planner(file, device, interval):
    """Rebuild the same eager planner at either observation cadence."""
    if type(interval) is not int or interval not in (5, 10):
        raise ValueError("Expected five or ten commands per image")
    path = Path(file)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    spec = validate(obj)
    model = (
        retry.build(path, str(device), "widen")
        if interval == 5
        else Ten(path, str(device), OPTIONS["long25"])
    )
    placement.install(model, "wide")
    actor = getattr(model, "actor", model)
    actor.risk = uncertainty.TRIALS["pose"]
    actor.signs = torch.tensor(uncertainty.SIGNS, dtype=torch.float32, device=device)
    actor.refine = MethodType(uncertainty.refine, actor)
    model.meta.update(
        model=NAME,
        v2_spec=spec,
        rollout_spec=obj["rollout_spec"],
        uncertainty=dict(**asdict(actor.risk), paths=uncertainty.KEEP, checks=uncertainty.REPEATS),
    )
    swept.install(model, "half")
    duration.install(model)
    meta = model.meta
    if (
        meta["seed"] != spec["seed"]
        or meta["updates"] != UPDATES
        or meta["parameters"] != PARAMETERS
        or meta["calibration_values"] != 1464
        or meta["forecasts"] != 641
    ):
        raise ValueError("Inconsistent Unified v2 parameter count or planning budget")
    return model


def controller(file, device="cpu", *, interval=5, accelerate=False):
    """Load a full model. Use a fresh Session on reset and a fixed RGB goal.

    A 224 x 224 goal image allows automatic registration from visible edges.
    Other resolutions go directly to the common encoder. CUDA capture is
    intended for one serial stream. It leaves camera and response estimation
    outside the captured graph.
    """
    model = _planner(file, device, interval)
    calibrated = adaptation.wrap(model, model.meta["v2_spec"]["estimator"])
    if accelerate:
        from .combined_graph import capture

        calibrated = capture(calibrated)
    return Registered(calibrated)
