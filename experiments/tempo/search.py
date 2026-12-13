"""Development search on the frozen visual predictor. No simulator calls."""

from __future__ import annotations

import math

import torch

from fiber.contour.controller import ContourPolicy
from fiber.contour.search import DeadlineSearch
from fiber.pro.model import local, rot
from fiber.pro.policy import Packed
from fiber.pro.search import ArcSearch, circle, cross, pick, unit


def lift(start, anchors, speeds, ticks, response):
    """Follow a piecewise path in coordinates of the pusher at rest.

    For a finite velocity response, each new command displaces the eventual
    resting point by the sum of the taps. Timing the segments in that space
    admits different speeds for approach, turning and settling.
    """
    pos = start
    duration = ticks[:, None]
    cumulative = 0.0
    plans = 0.0
    for target, speed in zip(anchors, speeds, strict=True):
        delta = (target - pos) @ response
        size = delta.abs().amax(-1, keepdim=True)
        span = (size / speed).clamp_min(1.0e-6)[..., None, :]
        finish = ((duration - cumulative) / span).clamp(0.0, 1.0)
        before = ((duration - cumulative - 1.0) / span).clamp(0.0, 1.0)
        plans = plans + delta[..., None, :] * (finish - before)
        pos = target
        cumulative = cumulative + span
    return plans.clamp(-1.0, 1.0)


def support(anchor, direction, attitude, centers, radii):
    """Intersect an approach line with the two estimated boxes, with clearance."""
    rel = local(anchor, attitude)[..., None, :] - centers
    d = local(direction, attitude)[..., None, :]
    inv = torch.where(d < 0, -1.0, 1.0) / d.abs().clamp_min(1.0e-4)
    origin = rel * inv
    half = (radii + 6.1) * inv.abs()
    lo, hi = (origin - half).amax(-1), (origin + half).amin(-1)
    best = torch.where(hi >= lo, hi, -90.0).amax(-1, keepdim=True)
    return torch.where(best > -80.0, best.clamp(-6.0, 44.0), 20.0)


def via(search, x, g, r):
    """Sample a useful side, an intermediate pose and a final stroke."""
    b = x.shape[0]
    p, o, t = x[..., :2], x[..., 2:4], x[..., 4:6]
    if search.method != "static":
        k = search.m.kernel
        p = p + x[..., 6:8] @ (k[1] + k[2]) + x[..., 8:10] @ k[2]
    goal = g[:, None, 2:4]
    c = search.m.offset.view(b, search.n, 2, 2)[:, 0:1]
    radii = search.m.radius.view(b, search.n, 2, 2)[:, 0:1]
    areas = radii.prod(-1)
    size = ((c.square() + radii.square() / 3).sum(-1) * areas).sum(-1, keepdim=True) / areas.sum(
        -1, keepdim=True
    )
    delta = goal - o
    dist = delta.norm(dim=-1, keepdim=True)
    ang = local(g[:, None, 4:6], t)
    turn = torch.atan2(ang[..., 1:], ang[..., :1])

    def f(i):
        return r[..., i : i + 1]

    # A fraction of the proposed routes complete most of the turn early.
    # Others leave some for the final contact or avoid turning until then.
    portion = 0.28 + 0.50 * f(0)
    fraction = torch.where(f(1) < 0.4, 0.79 + f(1) * 0.55, f(1) - 0.35)
    if "together" in search.options:
        fraction = portion
    # Draw a bowed path, in either direction, in the workspace.
    span = (0.22 * dist + 14.0).clamp_max(37.0)
    offset = (f(2) - 0.5) * span * torch.where(f(3) < 0.7, 0.88, 2.4)
    mid = o + portion * delta + cross(unit(delta)) * offset
    mid = mid.clamp(22.0, 201.0)
    d1 = unit(mid - o)
    d1 = rot(d1, circle((f(4) - 0.5) * torch.where(f(5) < 0.8, 0.64, 4.2)))
    d2 = unit(goal - mid)
    d2 = rot(d2, circle((f(6) - 0.5) * 0.74))
    first = (mid - o).norm(dim=-1, keepdim=True)
    second = (goal - mid).norm(dim=-1, keepdim=True)
    frac = turn * fraction

    def hit(d, att, ang, len_, eps):
        lever = (-ang * size / (len_ + 9.0)).clamp(-18.0, 18.0)
        lateral = lever + (eps - 0.5) * torch.where(f(7) < 0.65, 19.0, 40.0)
        arm = cross(d) * lateral
        edge = support(arm, d, att, c, radii)
        return arm - edge * d

    contact = hit(d1, t, frac, first, f(8))
    after = hit(d2, rot(t, circle(frac)), turn - frac, second, f(9))
    # A two-sided bypass trades extra travel against arriving behind the piece.
    stage = (o + contact - d1 * (f(10) * 11.0)).clamp(9.0, 214.0)
    v = cross(d1)
    close = (p - stage).norm(dim=-1, keepdim=True) < 17.0
    side = ((p - o) * v).sum(-1, keepdim=True).sign() * torch.where(f(11) < 0.75, 1.0, -1.0)
    depth = ((p - o) * d1).sum(-1, keepdim=True)
    lane = (o + v * side * (32.0 + f(12) * 20.0) + d1 * (f(13) - 0.66) * 33.0).clamp(9.0, 214.0)
    around = (depth > -5.0) & (f(10) < 0.78) & (~close)
    lane = torch.where(around, lane, p)
    stage = torch.where(close, p, stage)
    # Go through the first push and either change contact or sweep directly.
    pivot = (mid + contact + d1 * (3.0 + 12.0 * f(13))).clamp(9.0, 214.0)
    rejoin = (mid + after).clamp(9.0, 214.0)
    rejoin = torch.where(f(5) < 0.50, pivot, rejoin)
    finish = (goal + after + d2 * (7.0 + 28.0 * f(12))).clamp(9.0, 214.0)
    if "line" in search.options:
        finish = (goal + contact + d1 * (12.0 + 28.0 * f(12))).clamp(9.0, 214.0)
        pivot = finish
        rejoin = finish
    pace = torch.where(f(7) > 0.21, 1.0, 0.55 + 2 * f(7))
    if "rush" in search.options:
        pace = 1.0
    return lift(
        p,
        [lane, stage, pivot, rejoin, finish],
        [1.0, 1.0, pace, 1.0, pace],
        search.times,
        search.steady,
    )


class Subgoals(DeadlineSearch):
    def __init__(self, model, options, method):
        super().__init__(model, method)
        self.options = options
        if "branch" in options:
            rollout = model.rollout

            def capture(x, a):
                self.predicted = rollout(x, a)
                return self.predicted

            model.rollout = capture

    def approach(self, x, g, count):
        if self.method == "smooth":
            return super().approach(x, g, count)
        old = ArcSearch.approach(self, x, g, count)
        # Use the Gaussian draw already allocated for the smooth control.
        draw = torch.randn(len(x), count, 2, 7, device=x.device).flatten(-2)
        self.samples = 0.5 * (1.0 + torch.erf(draw / math.sqrt(2.0)))
        if "via" in self.options:
            candidates = via(self, x[:, None], g, self.samples)
            mix = 120 if "many" in self.options else 72
            old = torch.cat([old[:, : count - mix], candidates[:, count - mix :]], 1)
        if self.method == "chord":
            prefix = old[..., :-2, :]
            return torch.cat(
                [prefix.mean(-2, keepdim=True).expand_as(prefix), old[..., -2:, :]], -2
            )
        return old

    def split(self, x, g, keep, states, new):
        # Continue from the predicted object pose at a subgoal. The prefix
        # remains fixed and the suffix is generated from the predicted state.
        b, n, h = states.shape[:3]
        amount = 96 if "many" not in self.options else 144
        r = self.samples[:, :amount]
        v = states.repeat(1, amount // n, 1, 1)
        seed = keep.repeat(1, amount // n, 1, 1)
        moved = (v[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1) > 1.0
        hit = torch.where(moved.any(-1), moved.int().argmax(-1) + 1, 1)
        left = self.left.clamp(1.0, self.h)
        width = (left - hit).clamp_min(1)
        t = (hit + (r[..., 12] - 0.24) * width).long().clamp(1, h - 1)
        state = v.gather(2, (t - 1)[..., None, None].expand(-1, -1, 1, 15)).squeeze(2)
        direct = via(self, state, g, r)
        k = torch.arange(h, device=x.device) - t[..., None]
        suffix = direct.gather(2, k.clamp_min(0)[..., None].expand(-1, -1, -1, 2))
        child = torch.where(k[..., None] < 0, seed, suffix)
        return torch.cat([new[:, :-amount], child], 1)

    def __call__(self, x, g, warm, scale):
        if "branch" not in self.options:
            return super().__call__(x, g, warm, scale)
        fresh = self.approach(x, g, 3 * self.n // 4)
        saved = self.perturb(warm, self.n // 4, self.jitter * 1.4)
        a = torch.cat([fresh, saved], 1)
        first = self.cost(x, g, a, scale)
        rank = first.topk(self.keep, 1, largest=False).indices
        keep = pick(a, rank)
        states = pick(self.predicted.view(len(x), self.n, self.h, -1), rank)
        plans = self.perturb(keep, self.n, self.jitter)
        second = self.split(x, g, keep, states, plans)
        best = self.cost(x, g, second, scale).topk(self.keep, 1, largest=False)
        return pick(second, best.indices), best.values[:, 0]


@torch.no_grad()
def controller(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Subgoals(policy.model, options, method)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
