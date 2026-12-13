"""Spend some or all of the 72 inverse-flow slots on speed-conditioned proposals."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .grace import DRAWS, run
from .rally import OUT, restore

FOLDER = Path("results/tempo-rally")
# Checkpoint, initial slots, replace second-stage continuation, fastest tag, timely tag
TRIALS = {
    "all": ("rally", 72, True, 1.0, 1.0),
    "start": ("rally", 72, False, 1.0, 1.0),
    "split": ("rally", 36, False, 1.0, 1.0),
    "tail": ("rally", 0, True, 1.0, 1.0),
    "eager": ("rally", 72, True, 1.5, 1.5),
    "ordinary": ("rally", 72, True, -1.0, 1.0),
    "action": ("action", 72, True, 1.0, 1.0),
    "pooled": ("pooled", 72, True, 0.0, 0.0),
}


class Partition:
    """Pass the original noise to each generator, with no additional draws."""

    def __init__(self, base, alternative, slots, continuation):
        self.base = base
        self.alternative = alternative
        self.slots = slots
        self.continuation = continuation

    def sample(self, x, g, boxes, noise, n=5):
        if noise.shape[1] == 1:
            model = self.alternative if self.continuation else self.base
            return model.sample(x, g, boxes, noise, n)
        if noise.shape[1] != 72:
            raise ValueError("Expected 72 candidate sequences")
        if self.slots == 0 or self.slots == 72:
            model = self.alternative if self.slots else self.base
            return model.sample(x, g, boxes, noise, n)
        prefix = self.alternative.sample(x, g, boxes, noise[:, : self.slots], n)
        suffix = self.base.sample(x, g, boxes, noise[:, self.slots :], n)
        return torch.cat((prefix, suffix), 1)


@torch.no_grad()
def make(tag, fit, *, device="cuda", batch=COUNT, graph=True, rectify=False, out=OUT, seed=0):
    model, slots, continuation, fastest, timely = TRIALS[tag]
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    with torch.random.fork_rng(devices=[]):
        flow = restore(model, seed, device, out)
    flow.fastest, flow.timely = fastest, timely
    p.search.flow = Partition(p.search.flow, flow, slots, continuation)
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
