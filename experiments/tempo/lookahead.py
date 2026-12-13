"""Time-to-go estimates at predicted events instead of only fixed offsets.

A short estimate taken near the first nudge may be more useful than one
taken many impacts later. Charge elapsed time when comparing predictions
made at different points. Otherwise doing nothing until move 14 can look
artificially cheap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.pro.search import error
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.features import encode
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .grace import DRAWS, run

FOLDER = Path("results/tempo-lookahead")
# Fraction for the event estimate, schedule, implementation.
TRIALS = {
    "zero": (0.0, "contact", "both"),
    "contact": (1.0, "contact", "only"),
    "progress": (1.0, "progress", "only"),
    "early": (1.0, "early", "only"),
    "mix": (0.33, "contact", "both"),
    "tough": (0.50, "progress", "gate"),
    "split": (0.5, "early", "both"),
}


def moments(x, y, left, mode):
    """Select five future frames per path. Output one-based indices."""
    horizon = y.shape[-2]
    displacement = y[..., 2:4] - x[:, None, None, 2:4]
    angle = y[..., 4:6] - x[:, None, None, 4:6]
    moved = displacement.square().sum(-1) + 24.5**2 * angle.square().sum(-1) > 1.0
    steps = torch.arange(1, horizon + 1, device=x.device)
    last = (left.long() - 1).clamp(1, horizon)
    change = torch.where(moved, steps, horizon).amin(-1).minimum(last)
    if mode == "contact":
        points = torch.stack([change + j for j in (-2, -1, 0, 1, 3)], -1)
        return points.clamp_min(1).minimum(last)
    if mode == "early":
        return torch.stack(
            [torch.ones_like(change), (change + 1) // 2, change, change + 1, change + 2], -1
        ).minimum(last)
    if mode != "progress":
        raise ValueError("Unknown schedule")
    # Choose the first movement, midpoint of the motion and end of the
    # useful forecast. The travel includes turn and translation.
    state = y[..., 2:6]
    prior = torch.cat((x[:, None, None, 2:6].expand_as(state[:, :, :1]), state[:, :, :-1]), -2)
    delta = state - prior
    travel = (delta[..., :2].square().sum(-1) + 24.5**2 * delta[..., 2:].square().sum(-1)).sqrt()
    dist = torch.where((steps <= last) & (steps >= change[..., None]), travel, 0.0).cumsum(-1)
    mid = torch.where(2 * dist >= dist[..., -1:], steps, horizon).amin(-1)
    mid = mid.maximum(change).minimum(last)
    return torch.stack([(change + 1) // 2, change, mid, (mid + last) // 2, last.expand_as(mid)], -1)


def duration(cdf, at, left, arrival):
    """Charge elapsed commands, expected remaining duration and miss risk."""
    slots = (left.long() - at - 1).clamp(0, cdf.shape[-1] - 1)
    probability = cdf.gather(-1, slots[..., None]).squeeze(-1)
    later = (1.0 - cdf).sum(-1) + 4.0 * (1.0 - cdf[..., -1]) + 5.5 * (1.0 - probability)
    return torch.where(arrival[..., None] <= at, arrival[..., None].float(), at + later)


class Look(TempoSearch):
    def cost(self, x, g, a, scale):
        self.state = x
        return super().cost(x, g, a, scale)

    def remaining(self, y, g):
        b = len(y)
        at = moments(self.state, y, self.left, self.mode)
        chosen = y.gather(2, (at - 1)[..., None].expand(-1, -1, -1, y.shape[-1]))
        goal = g[:, None, None]
        boxes = self.boxes(b)
        cdf = self.critic(encode(chosen, goal, boxes[:, None, None])).sigmoid()
        d, a = error(y, goal)
        first = torch.where(
            (d <= 8.25) & (a < 0.33), torch.arange(1, self.h + 1, device=y.device), self.h + 1
        ).amin(-1)
        values = duration(cdf, at, self.left, first)
        # Centering by a constant common to all candidates preserves order.
        adjusted = (values * self.ws).sum(-1) - self.left.clamp(1, self.h) * 0.40
        adjusted = torch.where(self.left > 1, adjusted, 0.0)
        if self.method_time == "only":
            if self.weight != 1.0:
                raise ValueError("Expected full event weight")
            return adjusted
        ordinary = super().remaining(y, g)
        weight = self.weight
        if self.method_time == "gate":
            now = self.critic(encode(self.state, g, boxes)).sigmoid()
            idx = (self.left.long() - 1).clamp(0, 15)
            chance = now.gather(1, idx.expand(b, 1))
            weight = weight * ((0.98 - chance) * 2.0).clamp(0.0, 1.0)
        return torch.lerp(ordinary, adjusted, weight)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Look(p.model, p.search.flow, p.search.critic)
    s.weight, s.mode, s.method_time = TRIALS[tag]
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
