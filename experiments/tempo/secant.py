"""Estimate local command corrections from forecasts already paid for in round one.

Each parent has a different neighborhood in the predicted contact embedding.
Regress changes of controls on changes in landing pose relative to that parent,
then apply the fitted map to the remaining pose error. Adjusted paths have to
earn their place under the ordinary scorer in round two.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.model import local
from fiber.pro.policy import Packed
from fiber.pro.search import error, pick
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .diversity import Capture, describe
from .grace import DRAWS, run

FOLDER = Path("results/tempo-secant")
# Descriptor, neighborhood size, correction slots, only in final k moves, ridge, aim.
TRIALS = {
    "none": ("code", 16, 0, 0, 2.0, "best"),
    "code": ("code", 16, 40, 0, 2.0, "best"),
    "motion": ("motion", 16, 40, 0, 2.0, "best"),
    "action": ("action", 16, 40, 0, 2.0, "best"),
    "global": ("plain", 16, 40, 0, 2.0, "best"),
    "close": ("code", 8, 24, 0, 0.9, "best"),
    "last": ("code", 16, 40, 4, 2.0, "best"),
    "limit": ("code", 16, 40, 0, 2.0, "last"),
    "mix": ("pair", 24, 56, 0, 3.0, "best"),
}


def displace(target, center):
    vec = local(target[..., 4:6], center[..., 4:6])
    yaw = torch.atan2(vec[..., 1:], vec[..., :1])
    return torch.cat([target[..., 2:4] - center[..., 2:4], 24.5 * yaw], -1)


def choose(states, goal, left, aim):
    """Each elite sets a common comparison time for itself and all its neighbors."""
    h = states.shape[-2]
    last = left.long().clamp(1, h) - 1
    if aim == "last":
        return last.expand(states.shape[:2])
    if aim != "best":
        raise ValueError(aim)
    d, a = error(states, goal[:, None, None])
    t = torch.arange(h, device=d.device)
    gap = torch.maximum(d, 24.5 * a)
    return torch.where(t <= last, gap + 0.15 * t, torch.inf).argmin(-1)


def neighborhood(desc, rank, delta, neighbors):
    # Select bandwidth from other plans. The shared parent contributes a
    # zero secant. The ridge term below stays finite for identical plans.
    anchor = desc.gather(1, rank[..., None].expand(-1, -1, desc.shape[-1]))
    dist = (desc[:, None] - anchor[:, :, None]).square().sum(-1)
    band = dist.topk(neighbors + 1, largest=False).values[..., -1:]
    cost = dist / band.clamp_min(1.0e-6) + delta.square().sum(-1) / (24.0**2)
    return (-cost).softmax(-1)


def solve(a, b):
    """Small positive definite solve without a synchronizing status check on CUDA."""
    r, s, t = a.unbind(-2)
    p = torch.linalg.cross(s, t)
    q = torch.linalg.cross(t, r)
    u = torch.linalg.cross(r, s)
    inv = torch.stack((p, q, u), -2)
    return (inv * b[..., None, :]).sum(-1) / (p * r).sum(-1, keepdim=True).clamp_min(1.0e-9)


def correct(delta, desired, weights, commands, parent, ridge):
    """Weighted least squares through a parent, with three predictors per neighbor."""
    z = weights[..., None] * delta
    a = (delta[..., None] * z[..., None, :]).sum(-3)
    a = a + torch.diag_embed(torch.full_like(desired, ridge**2))
    v = solve(a, desired)
    coeff = (v[..., None, :] * z).sum(-1)
    # Subtracting the parent after accumulation avoids a B x K x N x H copy.
    return (coeff @ commands.flatten(-2)).unflatten(-1, parent.shape[-2:]) - parent * coeff.sum(-1)[
        ..., None, None
    ]


def adjust(x, g, actions, states, codes, rank, left, config):
    descriptor, width, _, _, ridge, aim = config
    b, n, h, d = states.shape
    parents = pick(actions, rank)
    moment = choose(pick(states, rank), g, left, aim)
    # B x 8 x N states, all at the moment selected for that parent.
    pool = states.transpose(1, 2).gather(1, moment[..., None, None].expand(-1, -1, n, d))
    current = pool.gather(2, rank[..., None, None].expand(-1, -1, 1, d))
    delta = displace(pool, current)
    desired = displace(g[:, None], current.squeeze(2))
    if descriptor == "plain":
        desc = actions.new_zeros((b, n, 1))
    else:
        desc = describe(x, states, codes, actions, left, descriptor)
    weights = neighborhood(desc, rank, delta, width)
    change = correct(delta, desired, weights, actions, parents, ridge)
    ticks = torch.arange(h, device=x.device)
    valid = (ticks <= moment[..., None])[..., None]
    return torch.where(valid, change, 0.0).clamp(-0.8, 0.8)


def substitute(second, change, noise, left, config):
    _, _, slots, limit, _, _ = config
    k = change.shape[1]
    if slots == 0:
        return second
    if slots % k or slots + k > 96:
        raise ValueError("Keep the first eight and every branch")
    base = second[:, :k].repeat(1, slots // k, 1, 1)
    raw = second[:, k : k + slots]
    step = change.repeat(1, slots // k, 1, 1)
    exact = torch.arange(slots, device=raw.device)[None, :, None, None] < k
    gain = torch.where(exact, 1.0, 0.4 + 1.5 * noise[:, :slots, 7, None, None])
    blend = torch.where(exact, 0.0, 0.1 + 0.65 * noise[:, :slots, 9, None, None])
    updates = (base + gain * step + blend * (raw - base)).clamp(-1, 1)
    if limit:
        updates = torch.where(left <= limit, updates, raw)
    return torch.cat([second[:, :k], updates, second[:, k + slots :]], 1)


class Secant(TempoSearch):
    def split(self, x, g, keep, states, new):
        refined = super().split(x, g, keep, states, new)
        if self.config[2] == 0:
            return refined
        b, n, h = self.first.shape[:3]
        change = adjust(
            x,
            g,
            self.first,
            self.predicted.view(b, n, h, -1),
            self.m.codes.view(b, n, h, -1),
            self.ids,
            self.left,
            self.config,
        )
        return substitute(refined, change, self.samples, self.left, self.config)

    def __call__(self, x, g, warm, scale):
        fresh = self.approach(x, g, 144)
        saved = self.perturb(warm, 48, self.jitter * 1.4)
        self.first = torch.cat([fresh, saved], 1)
        scores = self.cost(x, g, self.first, scale)
        self.ids = scores.topk(self.keep, 1, largest=False).indices
        parents = pick(self.first, self.ids)
        second = self.perturb(parents, self.n, self.jitter)
        states = pick(self.predicted.view(len(x), self.n, self.h, -1), self.ids)
        plans = self.split(x, g, parents, states, second)
        best = self.cost(x, g, plans, scale).topk(self.keep, 1, largest=False)
        return pick(plans, best.indices), best.values[:, 0]


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Secant(Capture(p.model), p.search.flow, p.search.critic)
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
