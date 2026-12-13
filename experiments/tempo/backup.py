"""Retain the strict objective unless a later approach is worth considering."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.pro.search import error, pick
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.features import encode
from fiber.tempo.search import TempoSearch

from .brake import Brake
from .fallback import Adaptive
from .grace import DRAWS, Grace, choose, run

FOLDER = Path("results/tempo-backup")
# Probability threshold, whether to look again after round one,
# second chance threshold, and whether to aim for an intermediate arrival.
CONDITIONS = {
    "rare": (0.002, False, 0.0, False),
    "third": (0.03, False, 0.0, False),
    "shift": (0.03, False, 0.0, True),
    "check": (0.03, True, 0.10, False),
    "middle": (0.12, True, 0.20, True),
    "stop": (0.0, False, 0.0, False),
}


def chance(cdf, ticks):
    """Probability of arriving within the allotted ticks for each row."""
    idx = (ticks.long() - 1).clamp(0, cdf.shape[-1] - 1)
    return torch.gather(cdf, -1, idx)


def horizon(ticks, cdf, adaptive):
    end = ticks + 5.0
    if not adaptive:
        return end
    # Try to save time even on the back-up plan. Never select an earlier
    # date than the original target or a later one than the short extension.
    reached = cdf >= 0.4
    first = 1 + reached.long().argmax(-1, keepdim=True)
    eta = torch.where(reached.any(-1, keepdim=True), first, 17)
    return torch.maximum(ticks, torch.minimum(end, eta.float()))


class Backup(Adaptive):
    """Condition the second search round on whether a fast route looks possible."""

    def __call__(self, x, g, warm, scale):
        target = self.left
        d, a = error(x, g)
        original = target.expand(len(x), 1)
        current = self.critic(encode(x, g, self.boxes(len(x)))).sigmoid()
        threshold, double, self.second, adaptive = CONDITIONS[self.name]
        self.revisit = double
        self.allow = (original > 0) & (chance(current, original) < threshold)
        self.extra = horizon(original, current, adaptive)
        self.left = choose(target, (d <= 10.5) & (a < 0.40), 5)
        if not double:
            self.left = torch.where(self.allow, self.extra, self.left)
        try:
            return TempoSearch.__call__(self, x, g, warm, scale)
        finally:
            self.left = target

    def cost(self, x, g, a, scale):
        score = super().cost(x, g, a, scale)
        if not self.revisit:
            return score
        self.revisit = False
        # Only inspect predictions that have already been scored. No
        # additional search, contact forecast or simulator queries.
        b = len(x)
        best = score.topk(self.keep, 1, largest=False).indices
        y = pick(self.predicted.view(b, self.n, self.h, -1), best)
        dist, turn = error(y, g[:, None, None])
        early = (self.times <= self.left[:, None, :]).expand_as(dist)
        possible = ((dist < 9.0) & (turn < 0.36) & early).any((1, 2))[:, None]
        # One proposed command followed by the time predictor on its
        # predicted state offers a second estimate for the same budget.
        z = encode(y[:, :, 0], g[:, None], self.boxes(b)[:, None])
        prob = self.critic(z).sigmoid()
        left = (self.left - 1)[:, None].expand(-1, self.keep, 1)
        plausible = (chance(prob, left).amax(1) >= self.second) & (self.left > 1)
        change = self.allow & ~possible & ~plausible
        self.left = torch.where(change, self.extra, self.left)
        return score


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    p.search = Backup(p.model, p.search.flow, p.search.critic)
    p.search.name = tag
    p.solver = Packed(p.search, batch, graph)
    return Brake(Grace(p, prefix=16, corner=True), "spin")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(CONDITIONS))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
