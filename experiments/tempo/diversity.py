"""Retain eight routes that anticipate different contacts.

The same 192 calls per round produce both object motion and a visual code.
Only the choice of parents or next-move warm starts changes. A retained
parent may be a different candidate, but it is never a new rollout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.pro.search import pick
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .grace import DRAWS, run

FOLDER = Path("results/tempo-diversity")
# Distance, strength, rounds affected, number of original top slots to protect.
TRIALS = {
    "zero": ("code", 0.0, "first", 2),
    "code": ("code", 1.0, "first", 2),
    "motion": ("motion", 1.0, "first", 2),
    "action": ("action", 1.0, "first", 2),
    "pair": ("pair", 1.0, "first", 2),
    "steady": ("code", 0.55, "first", 4),
    "reach": ("code", 2.50, "first", 1),
    "memory": ("code", 1.0, "second", 2),
    "both": ("code", 1.0, "both", 2),
}


class Capture:
    """Keep each contact code already returned by step, in temporal order."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def rollout(self, x, a):
        states = []
        codes = []
        for j in range(a.shape[-2]):
            x, z = self.model.step(x, a[..., j, :])
            states.append(x)
            codes.append(z)
        self.codes = torch.stack(codes, -2)
        return torch.stack(states, -2)


def describe(x, y, codes, actions, left, kind):
    """Compare contact onset, two later moves and one previous move.

    Clamp the measured times to the remaining entry budget. A path with no
    predicted motion uses the last available step. Units across the three
    descriptors are normalized again when computing the distance matrix.
    """
    n, h = y.shape[1:3]
    limit = left.clamp(1, h).long() - 1
    axis = torch.arange(h, device=y.device)
    moved = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1) > 1.0
    onset = torch.where(moved, axis, h).amin(-1).minimum(limit)
    steps = torch.stack(
        [(onset - 1).clamp_min(0), onset, (onset + 2).minimum(limit), (onset + 5).minimum(limit)],
        -1,
    )

    def read(a):
        return a.gather(2, steps[..., None].expand(-1, -1, -1, a.shape[-1])).flatten(-2)

    if kind == "action":
        return read(actions)
    if kind == "code":
        return read(codes)
    if kind == "motion":
        phase = read(torch.cat((y[..., :4] / 15.0, y[..., 4:6] * 2.5), -1))
        return torch.cat([phase, onset[..., None].to(phase) / 2.5], -1)
    if kind == "pair":
        left_field = describe(x, y, codes, actions, left, "code")
        right_field = describe(x, y, codes, actions, left, "motion")

        def balance(a):
            c = a - a.mean(1, keepdim=True)
            return c / c.norm(dim=-1, keepdim=True).mean(1, keepdim=True).clamp_min(1.0e-6)

        return torch.cat((balance(left_field), balance(right_field)), -1)
    raise ValueError(kind)


def diverse(scores, features, strength, protect=2, k=8):
    """Greedily trade score for distance to the nearest retained path.

    Protect the first slots. The remaining candidates may earn a bounded
    bonus of at most strength times the gap between ranks one and sixteen.
    No data are pooled across episodes, even for distance normalization.
    """
    b, n = scores.shape
    if not (1 <= protect <= k <= n) or strength < 0 or features.shape[:2] != (b, n):
        raise ValueError("Shortlist shape or strength")
    c = features - features.mean(1, keepdim=True)
    norms = c.square().sum(-1)
    d2 = (norms[:, :, None] + norms[:, None, :] - 2.0 * (c @ c.transpose(1, 2))).clamp_min(0.0)
    d2 = d2 / d2.mean((1, 2), keepdim=True).clamp_min(1.0e-6)
    bonus = (scores[:, min(n - 1, 15)] - scores[:, 0]).clamp(1.0, 16.0) * strength
    nearest = d2[:, :protect].amin(1)
    idx = torch.arange(n, device=scores.device)[None, :].expand(b, -1)
    used = idx < protect
    chosen = [idx[:, :protect]]
    for _ in range(k - protect):
        cost = scores - bonus[:, None] * (1.0 - torch.exp(-2.0 * nearest))
        best = cost.masked_fill(used, torch.inf).argmin(1, keepdim=True)
        used = used | (idx == best)
        chosen.append(best)
        nearest = torch.minimum(nearest, d2.gather(1, best[..., None].expand(-1, -1, n)).squeeze(1))
    return torch.cat(chosen, 1)


class Different(TempoSearch):
    def retain(self, x, scores, a, round_name):
        ordinary = scores.topk(self.keep, 1, largest=False).indices
        if self.rounds not in ("both", round_name):
            return ordinary
        short = scores.topk(40, 1, largest=False)

        def extract(v):
            return pick(v.view(len(x), self.n, self.h, -1), short.indices)

        features = describe(
            x, extract(self.predicted), extract(self.m.codes), extract(a), self.left, self.kind
        )
        order = diverse(short.values, features, self.strength, self.protect, self.keep)
        chosen = short.indices.gather(1, order)
        # Preserve exact baseline tie ordering with the effect turned off.
        return torch.where((self.left >= 3) & (self.strength > 0), chosen, ordinary)

    def __call__(self, x, g, warm, scale):
        fresh = self.approach(x, g, 3 * self.n // 4)
        saved = self.perturb(warm, self.n // 4, self.jitter * 1.4)
        a = torch.cat((fresh, saved), 1)
        first = self.cost(x, g, a, scale)
        rank = self.retain(x, first, a, "first")
        keep = pick(a, rank)
        second = self.perturb(keep, self.n, self.jitter)
        states = pick(self.predicted.view(len(x), self.n, self.h, -1), rank)
        second = self.split(x, g, keep, states, second)
        scores = self.cost(x, g, second, scale)
        selected = self.retain(x, scores, second, "second")
        return pick(second, selected), scores.gather(1, selected)[:, 0]


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Different(Capture(p.model), p.search.flow, p.search.critic)
    s.kind, s.strength, s.rounds, s.protect = TRIALS[tag]
    p.search = s
    p.solver = Packed(s, batch, graph)
    return Extend(p, prefix=25, corner=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
