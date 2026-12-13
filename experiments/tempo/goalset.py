"""Condition inverse proposals on different parts of a visible goal region.

All motions and stopping decisions are still scored relative to the
unaltered RGB goal. An aim past the goal is a proposal to carry speed
into the region. It is never an acceptable substitute for reaching it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.model import local, rot
from fiber.pro.search import circle, unit
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .grace import DRAWS, run

FOLDER = Path("results/tempo-goalset")
# Shift pattern, number of first round proposals, also shift continuations.
TRIALS = {
    "none": ("near", 0, False),
    "near": ("near", 36, True),
    "through": ("through", 36, True),
    "angle": ("angle", 36, True),
    "slide": ("straight", 36, True),
    "mix": ("mix", 48, True),
    "all": ("mix", 72, True),
    "start": ("mix", 48, False),
    "later": ("mix", 0, True),
    "lateral": ("lateral", 36, True),
}


def nearest(delta, radius=7.9):
    """Smallest L-infinity displacement from zero into a disk centered at delta.

    At the first intersection of an expanding square and the disk, one
    square face or one corner touches the disk. In the corner case the two
    final absolute coordinates must agree. Return zero for a point inside.
    """
    a = delta.abs()
    gap = (a - a.flip(-1)).abs()[..., :1]
    longer = a >= a.flip(-1)
    extra = (2 * radius**2 - gap.square()).clamp_min(0).sqrt()
    edge = torch.where(longer, radius, 0.0)
    offset = torch.where(gap >= radius, edge, (extra + torch.where(longer, gap, -gap)) * 0.5)
    moved = (a - offset).clamp_min(0.0) * delta.sign()
    return torch.where(a.norm(dim=-1, keepdim=True) <= radius, 0.0, moved)


def aim(x, g, slot, mode):
    """All arrays share their leading dimensions. Slot is the existing sample index."""
    delta = g[..., 2:4] - x[..., 2:4]
    axis = unit(delta)
    phase = local(g[..., 4:6], x[..., 4:6])
    angle = torch.atan2(phase[..., 1:], phase[..., :1])
    turn = angle.clamp(-0.31, 0.31)
    edge = nearest(delta) - delta
    push = axis * 16.0
    blank = torch.zeros_like(turn)
    shift = torch.zeros_like(delta)
    if mode == "near":
        shift, spin = edge, -turn
    elif mode == "through":
        shift, spin = push, turn
    elif mode == "angle":
        spin = torch.where(slot % 2 == 0, -turn, turn)
    elif mode == "straight":
        shift, spin = torch.where(slot % 2 == 0, edge, push), blank
    elif mode == "lateral":
        side = torch.cat((-axis[..., 1:], axis[..., :1]), -1)
        shift, spin = side * torch.where(slot % 2 == 0, -7.75, 7.75), -turn
    elif mode == "mix":
        # Six combinations of along-track offset and requested rotation.
        shift = torch.where(slot % 3 == 0, edge, torch.where(slot % 3 == 1, push, axis * 30.0))
        spin = torch.where(slot % 2 == 0, -turn, turn)
    else:
        raise ValueError("Unknown aim")
    target = g[..., 2:4] + shift
    if mode in ("mix", "through", "straight"):
        target = target.clamp(11.0, 212.0)
    return torch.cat((g[..., :2], target, rot(g[..., 4:6], circle(spin))), -1)


class Region:
    """Change only the goal input to the inverse model. No extra paths."""

    def __init__(self, base, tag):
        self.base = base
        self.mode, self.wide, self.tail = TRIALS[tag]

    def parameters(self):
        return self.base.parameters()

    def sample(self, x, g, boxes, noise, n=5):
        b, m = noise.shape[:2]
        if m == 1:
            if not self.tail:
                return self.base.sample(x, g, boxes, noise, n)
            if b % 72:
                raise ValueError("Expected 72 branches per instance")
            slots = (torch.arange(b, device=x.device) % 72)[:, None]
            target = aim(x, g, slots, self.mode)
            return self.base.sample(x, target, boxes, noise, n)
        if m != 72:
            raise ValueError("Expected 72 initial paths")
        k = self.wide
        if not k:
            return self.base.sample(x, g, boxes, noise, n)

        def expand(v):
            return v[:, None].expand(-1, k, -1).reshape(b * k, -1)

        slots = torch.arange(k, device=x.device).repeat(b)[:, None]
        target = aim(expand(x), expand(g), slots, self.mode)
        plan = self.base.sample(
            expand(x), target, expand(boxes), noise[:, :k].reshape(b * k, 1, -1), n
        )
        first = plan.reshape(b, k, 14, 2)
        if k == m:
            return first
        other = self.base.sample(x, g, boxes, noise[:, k:], n)
        return torch.cat((first, other), 1)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    from fiber.pro.policy import Packed

    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    p.search.flow = Region(p.search.flow, tag)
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
