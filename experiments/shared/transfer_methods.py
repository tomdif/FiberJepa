"""Matched controls for Fiber-JEPA Unified. No task information crosses this boundary."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from types import MethodType

from fiber.learned_paths import build
from fiber.shared.policy import controller as shared
from fiber.unified import controller

from .transcript import check

FOLDER = Path("models/shared")
SWITCH = {
    "short": "prior_focus",
    "short_geo": "no_prior_641",
    "lean": "prior_full",
    "lean_geo": "no_prior_225",
}
METHODS = ("unified", "shared", "geometric", "straight", "unmapped", *SWITCH)


def weights(method, seed):
    check(method in METHODS, "Unknown method")
    model = f"tracker_shared_full_{seed}_local" if method == "shared" else f"prior_{seed}"
    return FOLDER / (model + ".pt")


def geometry_only(self, x, g, h, m, view, base, previous, cycle):
    # Corresponds to the same geometric population used before replacing
    # its last 64 slots with samples from the conditional trajectory model.
    return self.bank(x, g, m, view, base, previous)


def agent(method, seed, device="cuda"):
    path = weights(method, seed)
    if method == "shared":
        return shared(path, device)
    if method in SWITCH:
        return build(path, device, SWITCH[method])
    actor = controller(path, device)
    if method == "geometric":
        actor.sampling = replace(actor.sampling, samples=0)
        actor.meta["sampling"] = asdict(actor.sampling)
        actor.refine_bank = MethodType(geometry_only, actor)
    if method in ("straight", "unmapped"):
        change = {"straight": True} if method == "straight" else {"start": 1000000}
        actor.field.settings = replace(actor.field.settings, **change)
        actor.meta["map_settings"] = asdict(actor.field.settings)
    return actor
