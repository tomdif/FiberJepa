"""Test a residual on the original action budget, including partial applications."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .grace import DRAWS, run
from .swivel import OUT, TAGS, Swivel, restore

FOLDER = Path("results/tempo-swivel")
# Correction, multiplier, corrected prediction steps, late decisions only
TRIALS = {
    "pivot": ("pivot", 1.0, 14, False),
    "half": ("pivot", 0.5, 14, False),
    "local": ("pivot", 1.0, 3, False),
    "closing": ("pivot", 1.0, 14, True),
    "start": ("pivot", 1.0, 1, False),
    "pose": ("pose", 1.0, 14, False),
    "direct": ("direct", 1.0, 14, False),
    "zero": ("pivot", 0.0, 14, False),
}


class Partial(Swivel):
    def rollout(self, x, actions):
        path = []
        self.strength = self.amount * (self.left <= 5).float() if self.late else self.amount
        for j, action in enumerate(actions.unbind(-2)):
            model = self if j < self.limit else self.base
            x, _ = model.step(x, action)
            path.append(x)
        return torch.stack(path, -2)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False, folder=OUT, head=0):
    name, strength, limit, late = TRIALS[tag]
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    with torch.random.fork_rng(devices=[]):
        correction = restore(name, device, head, folder)
    model = Partial(p.model, correction, pivot=TAGS[name][0])
    model.amount, model.limit, model.late = strength, limit, late
    model.left = p.search.left
    p.search.m = model
    p.solver = Packed(p.search, batch, graph)
    return Extend(p, prefix=25, corner=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
