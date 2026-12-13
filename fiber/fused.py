"""Paired use of curved proposals and the measured response at the endpoint."""

from __future__ import annotations

from dataclasses import asdict, replace

import torch

from . import continuation, sweep
from .shared.tracker import load

WIDE = sweep.TRIALS["curve_big"]
START = replace(continuation.BASE, recipe="continuous", start=0)
NOW = replace(START, schedule=(5,))
SMALL = replace(NOW, recipe="medium")
NARROW = sweep.TRIALS["wrap_small"]
TRIALS = {
    "combined": (NOW, WIDE),
    "economy": (SMALL, NARROW),
    "lengthen": (START, WIDE),
    "gradual": (replace(START, start=25), WIDE),
    "sustain": (replace(START, start=25, schedule=(5, 5, 8)), WIDE),
    "insist": (replace(NOW, effort=0.45, joint=2, angle=1.0), WIDE),
    "open": (replace(NOW, effort=0.05, joint=0.5, angle=2.0), WIDE),
    "quiet": (replace(NOW, smooth=0.85, effort=0.6), WIDE),
    "precise": (replace(NOW, smooth=0.25, effort=0.25, angle=0.8), WIDE),
    "late": (replace(SMALL, schedule=(5, 8), start=25), NARROW),
    "sparse": (replace(SMALL, schedule=(5, 8)), NARROW),
}


class Unified(continuation.Longer):
    bank = sweep.Swept.bank

    def __init__(self, model, device, info, mobility, cfg, arc):
        if cfg.recipe != arc.recipe:
            raise ValueError("Mismatched budgets")
        super().__init__(model, device, info, mobility, cfg)
        self.arc = arc
        self.draw = sweep.samples(arc.count).to(device)
        self.meta["arcs"] = asdict(arc)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    info["calibration"] = packet["calibration"]
    return Unified(model, device, info, packet["mobility"], *TRIALS[name])
