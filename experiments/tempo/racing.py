"""Retiming and value-gradient experiments for the last few commands."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed
from fiber.pro.search import pick
from fiber.tempo.model import load

from .guided import Guided


def fast_forward(commands, times, factor=1.0):
    """Move along the same polyline in eventual-rest coordinates.

    For each segment reserve just enough time to keep each component of the
    command inside [-1,1]. Interpolate with the original duration for partial
    compression. Empty time at the end gives zero commands.
    """
    h = commands.shape[-2]
    speed = commands.abs().amax(-1)
    spans = 1.0 - factor * (1.0 - speed)
    finish = spans.cumsum(-1)
    begin = finish - spans
    end = times.view(*([1] * speed.ndim), h)
    overlap = torch.minimum(finish[..., None], end) - torch.maximum(begin[..., None], end - 1.0)
    weights = overlap.clamp_min(0.0) / spans.clamp_min(1.0e-6)[..., None]
    return (weights.transpose(-1, -2).contiguous() @ commands).clamp(-1.0, 1.0)


def slope_search(search, x, g, actions, scale):
    """Use a single derivative through the current predictor and time estimate.

    All 192 derivatives concern separate candidates. There is no gradient
    through the sensor, deliberation at the next tick, or real simulator.
    """
    with torch.enable_grad():
        a = actions.detach().requires_grad_(True)
        scores = search.cost(x, g, a, scale)
        delta = torch.autograd.grad(scores.sum(), a)[0]
    b, n, h, _ = actions.shape
    state = search.predicted.detach().view(b, n, h, -1)
    order = scores.detach().argsort(dim=1)
    ids = order[:, : search.keep]
    keep = pick(actions, ids)
    path = pick(state, ids)
    plans = search.perturb(keep, n, search.jitter)
    if "branch" in search.options:
        plans = search.split(x, g, keep, path, plans)
    num = 80 if "broad" in search.options else 56
    size = 2 * search.keep
    parents = order[:, :size].repeat(1, 2 + num // size)[:, :num]
    base = pick(actions, parents)
    direction = -torch.nan_to_num(pick(delta, parents)).clamp(-10000, 10000)
    direction = torch.where((base * direction > 0) & (base.abs() >= 0.999), 0.0, direction)
    if "coast" in search.options:
        # Include longer modes while retaining a small white component.
        basis = search.basis
        smooth = ((direction.transpose(-1, -2) @ basis.T) @ basis).transpose(-1, -2)
        direction = smooth + 0.15 * direction
    mag = direction.abs().amax((-1, -2), keepdim=True).clamp_min(1.0e-8)
    i = torch.arange(num, device=base.device)[None, :, None, None]
    rate = torch.where(
        i < size, 0.035, torch.where(i < 2 * size, 0.13, torch.where(i < 3 * size, 0.32, 0.70))
    )
    sign = (i >= 4 * size) & (i < 5 * size)
    v = torch.where(sign, direction.sign() * 0.12, direction / mag * rate)
    advanced = (base + v).clamp(-1.0, 1.0)
    candidates = torch.cat([keep, advanced, plans[:, search.keep + num :]], 1)
    second = search.cost(x, g, candidates, scale)
    best = second.topk(search.keep, 1, largest=False)
    return pick(candidates, best.indices), best.values[:, 0]


class Racing(Guided):
    def __init__(self, model, options, method, seed):
        super().__init__(model, options, method, seed)
        if "pupil" in options or "reclock" in options:
            self.critic = load(f"models/round1/tempo_time_{seed}.pt", self.device)
        if "pupil" in options or "redraw" in options:
            self.flow = load(f"models/round1/tempo_inverse_{seed}.pt", self.device)
        if "school" in options or "newclock" in options:
            self.critic = load(f"models/school/tempo_time_{seed}.pt", self.device)
        if "school" in options or "newflow" in options:
            self.flow = load(f"models/school/tempo_inverse_{seed}.pt", self.device)

    def approach(self, x, g, count):
        a = super().approach(x, g, count)
        flags = self.options
        if "compress" in flags:
            factor = 1.0 if "hard" in flags else 0.76
            quick = fast_forward(a, self.times, factor)
            start = 0 if "whole" in flags else 48
            a = torch.cat([a[:, :start], quick[:, start:]], 1)
        if "burst" in flags:
            rate = 1.74 if "hard" in flags else 1.31
            count = 9 if "long" in flags else 4
            size = torch.where(self.times <= count, rate, 1.0)
            a = (a * size[None, None, :, None]).clamp(-1.0, 1.0)
        if "punch" in flags:
            # Speed up only until just before the earliest rough contact time.
            gap = (x[:, :2] - x[:, 2:4]).abs().amax(-1) - 18.0
            time = gap / self.m.kernel[:3].sum(0).diagonal().mean()
            size = torch.where(self.times[None, :] <= time[:, None] + 0.9, 1.55, 1.0)
            a = (a * size[:, None, :, None]).clamp(-1.0, 1.0)
        return a

    def perturb(self, a, count, sigma):
        q = super().perturb(a, count, sigma)
        if "stall" not in self.options:
            return q
        # Time-compress part of the warm/refinement population, preserving elites.
        i = self.keep
        j = 32 if count == 48 else 56
        fast = fast_forward(q[:, i:j], self.times, 0.92)
        return torch.cat((q[:, :i], fast, q[:, j:]), 1)

    def __call__(self, x, g, warm, scale):
        if "slope" not in self.options:
            return super().__call__(x, g, warm, scale)
        candidates = torch.cat(
            (
                self.approach(x, g, 3 * self.n // 4),
                self.perturb(warm, self.n // 4, self.jitter * 1.4),
            ),
            1,
        )
        return slope_search(self, x, g, candidates, scale)


@torch.no_grad()
def racing(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Racing(policy.model, options, method, seed)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
