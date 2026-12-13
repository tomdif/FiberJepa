"""Change only the opening actions, then transfer the warm plans into Tempo."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .grace import DRAWS, run
from .impact import Propose
from .impact import read as contact
from .rally import restore
from .rally_trial import Partition
from .survivors import Rerank, read

FOLDER = Path("results/tempo-opening")
# Number of decisions, proposal type, weight of additional timing score.
TRIALS = {
    "one": (1, "rally", 0),
    "three": (3, "rally", 0),
    "mixed": (1, "split", 0),
    "contact": (1, "contact", 0),
    "check": (1, "base", 20),
    "together": (1, "rally", 20),
    "none": (0, "rally", 0),
}


class Opening(Extend):
    """Two search configurations with the same state, history and proposal RNG."""

    def __init__(self, p, initial, duration, graph):
        super().__init__(p, prefix=25, corner=True)
        self.duration = duration
        self.follow = (p.search, p.solver)
        self.start = (initial, Packed(initial, p.n, graph))

    @torch.no_grad()
    def act(self, image):
        p = self.policy
        p.search, p.solver = self.start if p.tick < self.duration else self.follow
        return super().act(image)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    n, kind, weight = TRIALS[tag]
    p = TempoPolicy(batch, device, seed=fit, graph=graph, rectify=rectify)
    flow = p.search.flow
    with torch.random.fork_rng(devices=[]):
        if kind == "contact":
            flow = Propose(flow, contact(fit, p.device), p.model.kernel, fraction=0.5, suffix=False)
        if kind in ("rally", "split"):
            flow = Partition(
                flow, restore("rally", 0, p.device), 72 if kind == "rally" else 36, kind == "rally"
            )
        if weight:
            start = Rerank(p.model, flow, p.search.critic)
            start.selector = read("paired", 0, p.device)
            start.weight, start.limit, start.penalty = weight, 32, 3.0
            start.minimum, start.maximum, start.both = 1, 16, False
        else:
            start = TempoSearch(p.model, flow, p.search.critic)
    return Opening(p, start, n, graph)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
