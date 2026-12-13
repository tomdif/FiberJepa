"""Check contact-code consistency on the best forty paths in each search round."""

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

from .diversity import Capture
from .echo import discrepancy
from .grace import DRAWS, run

FOLDER = Path("results/tempo-echo")
# Frame schedule, cost per unit mean disagreement, control signal.
TRIALS = {
    "zero": ("one", 0.0, "echo"),
    "one": ("one", 30.0, "echo"),
    "light": ("one", 8.0, "echo"),
    "strong": ("one", 110.0, "echo"),
    "three": ("three", 23.0, "echo"),
    "contact": ("onset", 23.0, "echo"),
    "closing": ("late", 30.0, "echo"),
    "reverse": ("one", -30.0, "echo"),
    "motion": ("one", 30.0, "travel"),
}


def moments(x, y, left, schedule):
    b, n, h = y.shape[:3]
    ticks = torch.arange(h, device=x.device)
    limit = left.long().clamp(1, h) - 1
    start = torch.zeros((b, n, 1), device=x.device, dtype=torch.long)
    if schedule in ("one", "late"):
        return start
    if schedule == "onset":
        p = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
        a = 24.5 * (y[..., 4:6] - x[:, None, None, 4:6]).norm(dim=-1)
        start = torch.where((p + a) > 1, ticks, h).amin(-1, keepdim=True)
    elif schedule != "three":
        raise ValueError(schedule)
    return (start + ticks[:3]).minimum(limit)


def adjust(score, ids, risk, weight):
    """Apply a relative penalty within the shortlist. Preserve all other costs."""
    q = risk * weight
    centered = q - q.amax(1, keepdim=True)
    return score.scatter(1, ids, score.gather(1, ids) + centered)


class Echo(TempoSearch):
    def cost(self, x, g, a, scale):
        score = super().cost(x, g, a, scale)
        b, n, h = a.shape[:3]
        ids = score.topk(40, 1, largest=False).indices
        y = pick(self.predicted.view(b, n, h, -1), ids)
        start = moments(x, y, self.left, self.schedule)

        def select(s):
            return s.gather(2, start[..., None].expand(-1, -1, -1, s.shape[-1]))

        future = select(y)
        if self.signal == "travel":
            risk = (future[..., 12:14].norm(dim=-1) + 24.5 * future[..., 14].abs()) * 0.006
        else:
            features = select(pick(self.m.codes.view(b, n, h, -1), ids))
            boxes = self.boxes(b)[:, None, None].expand(*future.shape[:-1], -1)
            encoded = self.m.code(torch.cat([future, boxes], -1))
            risk = discrepancy(features, encoded)
        # Repeated estimates at the last reachable move are counted once.
        weights = torch.cat((torch.ones_like(start[..., :1]), start.diff(dim=-1) > 0), -1).to(risk)
        penalty = (risk.clamp_max(0.24) * weights).sum(-1) / weights.sum(-1)
        if self.schedule == "late":
            penalty = penalty * (self.left <= 5).float()
        return adjust(score, ids, penalty, self.weight)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Echo(Capture(p.model), p.search.flow, p.search.critic)
    s.schedule, s.weight, s.signal = TRIALS[tag]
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
