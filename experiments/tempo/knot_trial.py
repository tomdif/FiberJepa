"""Change the allocation of learned proposals while preserving the original score."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.pro.search import unit
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .grace import DRAWS, run
from .knots import OUT, restore
from .opening import Opening
from .rally_trial import Partition

FOLDER = Path("results/tempo-knots")
# Network, initial proposal slots, continuation proposals, first N decisions only, gate.
TRIALS = {
    "event": ("event", 72, True, 0, False),
    "clock": ("clock", 72, True, 0, False),
    "pose": ("pose", 72, True, 0, False),
    "free": ("free", 72, True, 0, False),
    "split": ("event", 36, False, 0, False),
    "start": ("event", 72, False, 0, False),
    "one": ("event", 72, True, 1, False),
    "distant": ("event", 36, False, 0, True),
    "none": ("event", 0, False, 0, False),
}


class Distant(Partition):
    """Use the alternative only during a long approach to a possible contact."""

    def sample(self, x, g, boxes, noise, n=5):
        if noise.shape[1] == 1:
            return self.base.sample(x, g, boxes, noise, n)
        standard = self.base.sample(x, g, boxes, noise, n)
        candidate = self.alternative.sample(x, g, boxes, noise[:, : self.slots], n)
        q = x[:, :2] + x[:, 6:8] * 4.87 - x[:, 8:10] * 0.03
        o = x[:, 2:4]
        approach = (q - o + 22.0 * unit(g[:, 2:4] - o)).abs().amax(-1)
        first = torch.where(
            (approach > 79)[:, None, None, None], candidate, standard[:, : self.slots]
        )
        return torch.cat([first, standard[:, self.slots :]], 1)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False, folder=OUT, seed=0):
    which, slots, tail, ticks, gated = TRIALS[tag]
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    with torch.random.fork_rng(devices=[]):
        model = restore(which, p.device, seed, folder)
    flow = (Distant if gated else Partition)(p.search.flow, model, slots, tail)
    p.solver = Packed(p.search, batch, graph) if ticks else None
    if ticks:
        early = TempoSearch(p.model, flow, p.search.critic)
        return Opening(p, early, ticks, graph)
    p.search.flow = flow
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
