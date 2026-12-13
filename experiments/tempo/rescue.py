"""Full feedback pilots following the separate slide and pry diagnostics.

The eight hardest pairs were selected from known outcomes. Eight other
pairs are the first unused indices. All sixteen are development data now.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.sweep import Release, Sweep

from .corner_panel import verify
from .corner_trial import CLEAR, evaluate
from .gap_probe import HOT, ORDER

FOLDER = Path("results/tempo-rescue")
SELECT = ORDER[:16]
MIX = dict(speed=0.085, release=2, end=8)
TRIALS = {
    "lever": dict(release=2, end=8),
    "slow": dict(speed=0.085),
    "mix": MIX,
    "balance": dict(MIX, prefer=0.0),
    "creep": dict(MIX, speed=0.065),
    "wait": dict(MIX, target=8.95),
    "out": dict(pry=-0.105),
    "handoff": dict(end=2, free=9.9),
    "rapid": dict(MIX, free=10.0, direct=True, target=8.4),
    "again": dict(MIX, span=23, extra=16, patience=6),
}


class Turn(Sweep):
    """Keep pressing while reversing the lateral force after two pry commands."""

    def __init__(self, n, device, *, release=None, side=0.1, **params):
        options = dict(CLEAR, **params)
        options.pop("slide")
        super().__init__(n, device, **options)
        self.inward = self.pry
        self.lateral = side
        self.release = release

    def command(self, x, g, boxes, kernel, base, brake):
        if self.release is not None:
            # time increments within Sweep before the third command is issued.
            # No lateral override occurs outside phase four.
            turn = (self.phase == 4) & (self.time >= self.release - 1)
            self.pry = torch.where(turn, -self.lateral, self.inward)
        return super().command(x, g, boxes, kernel, base, brake)


def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    policy = TempoPolicy(batch, device, seed=fit, graph=graph, rectify=rectify)
    return Release(policy, partial(Turn, **TRIALS[tag]))


def run(tags, directory, verify_only):
    settings, cases = verify(weights=True)
    if len(set(SELECT)) != 16 or tuple(SELECT[:8]) != HOT:
        raise ValueError("Panel")
    selected = [settings[j] for j in SELECT]
    evaluate(tags, directory, 0, selected, cases[list(SELECT)], verify_only, make)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
