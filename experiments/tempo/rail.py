"""Move the predicted contact sideways while preserving the harder driven axis.

Round two normally adds smooth command noise. Replace a subset of those
proposals with lateral shifts distributed across available command capacity.
Use the motion predicted in round one. Every proposal is still scored in
round two by the original world model at the original deadline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.model import local
from fiber.pro.policy import Packed
from fiber.pro.search import cross, unit
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .grace import DRAWS, run

FOLDER = Path("results/tempo-rail")
# New slots, lateral width in command units, preserve leading axis, bias
# from predicted rotation error, return to old impulse after the touch, phase.
TRIALS = {
    "none": (0, 0.0, True, False, False, "touch"),
    "side": (40, 0.72, True, False, False, "touch"),
    "free": (40, 0.72, False, False, False, "touch"),
    "turn": (40, 0.72, True, True, False, "touch"),
    "back": (40, 0.72, True, False, True, "touch"),
    "small": (24, 0.32, True, True, False, "touch"),
    "wide": (64, 1.25, True, True, False, "touch"),
    "glide": (40, 0.72, True, True, False, "stroke"),
    "late": (40, 0.72, True, True, False, "late"),
}


def spread(commands, mask, request, protected=True):
    """A bounded increment with the requested sum if enough capacity exists.

    Each axis has a positive and a negative budget. If protecting the harder
    driven axis, only the other axis may change at each step. In a tie the
    first coordinate is protected. A zero request gives the input exactly.
    """
    allowed = mask[..., None]
    if protected:
        larger = commands[..., 0].abs() >= commands[..., 1].abs()
        allowed = allowed & torch.stack((~larger, larger), -1)
    sign = request.sign().unsqueeze(-2)
    slack = (1.0 - sign * commands) * allowed
    total = slack.sum(-2)
    amount = (request / total.clamp_min(1e-6)).clamp(-1, 1)
    return (commands + slack * amount.unsqueeze(-2)).clamp(-1, 1)


def geometry(x, g, y, left):
    h = y.shape[2]
    idx = torch.arange(h, device=x.device)
    last = left.long().clamp(1, h) - 1
    displacement = y[..., 2:4] - x[:, None, None, 2:4]
    turn = y[..., 4:6] - x[:, None, None, 4:6]
    moves = (displacement.norm(dim=-1) > 1.0) | (turn.norm(dim=-1) > 0.05)
    first = torch.where(moves, idx, h).amin(-1).minimum(last)
    finish = y.gather(2, last.expand(*first.shape, 1, y.shape[-1])).squeeze(2)
    short = g[:, None, 2:4] - x[:, None, 2:4]
    heading = unit(short)
    phase = local(g[:, None, 4:6], finish[..., 4:6])
    error = torch.atan2(phase[..., 1:], phase[..., :1])
    distance = short.norm(dim=-1, keepdim=True)
    torque = (-error * 260.0 / (distance + 25.0) / 17.7).clamp(-0.55, 0.55)
    return first, heading, torque


def steer(x, g, keep, states, new, samples, left, config):
    slots, width, protected, torque, restore, phase = config
    k = keep.shape[1]
    if slots == 0:
        return new
    if slots % k or slots + k > 96:
        raise ValueError("Retain the elites and all 96 branches")
    m = slots // k
    u = keep.repeat(1, m, 1, 1)
    t, axis, bias = geometry(x, g, states, left)
    touch = t.repeat(1, m)[..., None]
    idx = torch.arange(u.shape[2], device=x.device)
    r = samples[:, :slots]
    last = left.long().clamp(1, u.shape[2]) - 1
    cap = touch
    if phase == "stroke":
        cap = (touch + (r[..., 1:2] * 4).long()).minimum(last)
    elif phase == "late":
        cap = last.expand_as(touch)
    elif phase != "touch":
        raise ValueError(phase)
    # Pair equal and opposite displacements in adjacent sets of eight.
    q = torch.arange(slots, device=u.device)
    # Each parent must get the same magnitude in each pair of blocks.
    match = (q // (2 * k)) * k + q % k
    amplitude = width * (0.16 + 0.84 * r[:, match, 0:1])
    intercept = amplitude * torch.where(((q // k) % 2 == 0)[None, :, None], 1.0, -1.0)
    if torque:
        intercept = intercept + bias.repeat(1, m, 1)
    # For an unpaired final block aim for a smaller correction.
    if m % 2:
        intercept = torch.where((q >= (m - 1) * k)[None, :, None], intercept * 0.33, intercept)
    lateral = cross(axis) * intercept
    window = idx <= cap
    if phase == "late":
        window &= idx >= (last - 3)
    adjusted = spread(u, window, lateral, protected)
    if restore:
        after = (idx > cap) & (idx <= last)
        adjusted = spread(adjusted, after, (u - adjusted).sum(-2), protected)
    # Leave ordinary refinements in slots with no available change.
    raw = new[:, k : k + slots]
    valid = (adjusted - u).abs().amax((-1, -2), keepdim=True) > 1.0e-5
    v = torch.where(valid, adjusted, raw)
    return torch.cat((new[:, :k], v, new[:, k + slots :]), 1)


class Rail(TempoSearch):
    def split(self, x, g, keep, states, new):
        plans = super().split(x, g, keep, states, new)
        return steer(x, g, keep, states, plans, self.samples, self.left, self.config)


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Rail(p.model, p.search.flow, p.search.critic)
    s.config = TRIALS[tag]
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
