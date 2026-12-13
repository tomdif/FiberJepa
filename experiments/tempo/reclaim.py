"""Give the planner uninterrupted time after the first corner intervention."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.sweep import Release

from .corner_panel import verify
from .corner_trial import evaluate
from .rescue import MIX, SELECT, Turn

FOLDER = Path("results/tempo-reclaim")
# Delay at reset, reserved planning ticks after the first maneuver, force release
# after N active ticks (0 leaves the natural handoff), and Sweep overrides.
TRIALS = {
    "once": (0, 80, 0, MIX),
    "origin": (0, 80, 0, {}),
    "pause": (0, 15, 0, MIX),
    "short": (0, 80, 24, MIX),
    "medium": (0, 80, 32, MIX),
    "fast": (0, 80, 0, dict(MIX, speed=0.125)),
    "deep": (0, 80, 0, dict(MIX, target=8.95)),
    "open": (0, 80, 0, dict(MIX, start_open=12)),
    "delay": (7, 80, 0, MIX),
    "strict": (16, 80, 0, MIX),
}


class Reclaim(Turn):
    """One independent cooldown and optional hard limit per batch member."""

    def __init__(self, n, device, *, pause, limit, **options):
        if not 0 <= limit <= 80 or not 2 <= pause <= 80:
            raise ValueError("Invalid intervention clock")
        super().__init__(n, device, **options)
        self.reserve = pause
        self.limit = limit

    def command(self, x, g, boxes, kernel, base, brake):
        before = self.cool
        cmd, use = super().command(x, g, boxes, kernel, base, brake)
        # A just-ended attempt has a cool counter of 2, as distinct from
        # waiting at initial reset. Avoid resetting on future countdown ticks.
        handoff = ~use & (self.cool == 2) & (before == 0) & (self.usage > 0)
        if self.limit:
            stopped = use & (self.age >= self.limit)
            self.phase = torch.where(stopped, 0, self.phase)
            use &= ~stopped
            handoff |= stopped
        self.cool = torch.where(handoff, self.reserve, self.cool)
        return torch.where(use[:, None], cmd, base), use


def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    prefix, pause, limit, options = TRIALS[tag]
    policy = TempoPolicy(batch, device, seed=fit, graph=graph, rectify=rectify)
    return Release(policy, partial(Reclaim, pause=pause, limit=limit, **options), prefix=prefix)


def run(tags, directory, verify_only):
    specs, cases = verify(weights=True)
    evaluate(tags, directory, 0, [specs[k] for k in SELECT], cases[list(SELECT)], verify_only, make)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
