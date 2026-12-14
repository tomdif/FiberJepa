"""A shared controller for the controlled silhouette training experiment."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import MethodType

import torch

from . import adaptation, duration, placement, retry, swept, uncertainty, unified_v2
from .combined import PARAMETERS, Session
from .interval import Ten
from .morphology import Oriented
from .registration import Registered
from .spans import OPTIONS

__all__ = ["PARAMETERS", "Session", "controller"]
MODES = ("repeat", "varied", "signed")
STEPS = 16384
NAME = "Fiber-JEPA Unified with varied contact experience"


def validate(packet):
    info = packet.get("shape_spec", {})
    inherited = packet.get("v2_spec", {})
    seed = packet.get("seed")
    s = packet.get("stages", {})
    if (
        not isinstance(seed, int)
        or seed != info.get("seed")
        or seed != inherited.get("seed")
        or info.get("mode") not in MODES
        or info.get("updates") != STEPS
        or info.get("parameters") != 102500
        or inherited.get("version") != 2
        or inherited.get("contact") != unified_v2.CONTACT
        or inherited.get("duration") != duration.CONDITION
        or inherited.get("proposal") != unified_v2.PROPOSAL
        or inherited.get("estimator") != "discount"
        or packet.get("steps") != 62096 + STEPS
        or packet.get("step") != 62095 + STEPS
        or s
        != {"primary": 32000, "attention": 6000, "motion": 20000, "rollout": 4096, "shape": STEPS}
        or packet.get("prior_spec", {}).get("seed") != seed
        or packet.get("prior_spec", {}).get("steps") != 18000
        or packet.get("calibration", {}).get("seed") != seed
        or packet.get("rollout_spec", {}).get("seed") != seed
        or len(info.get("parent", "")) != 64
    ):
        raise ValueError("Expected a complete silhouette study checkpoint")
    return info


def planner(file, device, interval):
    if type(interval) is not int or interval not in (5, 10):
        raise ValueError("Choose five or ten commands per image")
    path = Path(file)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    info = validate(obj)
    policy = (
        retry.build(path, str(device), "widen")
        if interval == 5
        else Ten(path, str(device), OPTIONS["long25"])
    )
    placement.install(policy, "wide")
    actor = getattr(policy, "actor", policy)
    actor.lens = Oriented(actor.lens, info["mode"] == "signed")
    actor.risk = uncertainty.TRIALS["pose"]
    actor.signs = torch.tensor(uncertainty.SIGNS, dtype=torch.float32, device=device)
    actor.refine = MethodType(uncertainty.refine, actor)
    policy.meta.update(
        model=NAME,
        v2_spec=obj["v2_spec"],
        rollout_spec=obj["rollout_spec"],
        shape_spec=info,
        uncertainty=dict(**asdict(actor.risk), paths=uncertainty.KEEP, checks=uncertainty.REPEATS),
    )
    swept.install(policy, "half")
    duration.install(policy)
    meta = policy.meta
    if (
        meta["seed"] != info["seed"]
        or meta["updates"] != unified_v2.UPDATES + STEPS
        or meta["parameters"] != PARAMETERS
        or meta["calibration_values"] != 1464
        or meta["forecasts"] != 641
    ):
        raise ValueError("Inconsistent size, training or planning budget")
    return policy


def controller(file, device="cpu", *, interval=5, accelerate=False):
    """Reset with a new Session. One policy handles both rates and all tasks."""
    model = planner(file, device, interval)
    calibrated = adaptation.wrap(model, model.meta["v2_spec"]["estimator"])
    if accelerate:
        from .combined_graph import capture

        calibrated = capture(calibrated)
    return Registered(calibrated)
