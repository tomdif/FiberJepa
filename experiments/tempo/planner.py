"""Short-horizon ablations using the same fitted contact predictor."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.model import rot
from fiber.pro.policy import Packed
from fiber.pro.search import error, pick, unit

from .project import adjust, linearize
from .search import Subgoals


class Planner(Subgoals):
    def __init__(self, model, options, method):
        super().__init__(model, options, method)
        if "branch" not in options:
            original = model.rollout

            def capture(x, a):
                self.predicted = original(x, a)
                return self.predicted

            model.rollout = capture
        if "wide" in options:
            self.jitter = 0.52
        if "small" in options:
            self.jitter = 0.22

    def cost(self, x, g, a, scale):
        flags = self.options
        if not any(
            k in flags for k in ("rushcost", "debt", "close", "side", "now", "gauge", "soft")
        ):
            return super().cost(x, g, a, scale)
        b, n = a.shape[:2]
        start = x[:, None].expand(-1, n, -1)
        y = self.m.rollout(start.flatten(0, 1), a.flatten(0, 1)).view(b, n, self.h, -1)
        target = g[:, None, None]
        dist, angle = error(y, target)
        a0 = angle / 0.337
        d0 = dist / 8.45
        gap = torch.maximum(d0, a0)
        combined = (
            dist.square() + ((30.0 if "rushcost" in flags else 24.5) * angle).square()
        ).sqrt()
        corners = y[..., None, 2:4] + rot(self.m.rim.view(b, n, 1, 6, 2), y[..., None, 4:6])
        over = ((corners - 111.5).abs().amax((-1, -2)) - 109.4).clamp_min(0.0)
        move = y[..., 12:14].norm(dim=-1) + 20.0 * y[..., 14].abs()
        shift = target[..., 2:4] - y[..., 2:4]
        bearing = unit(shift)
        arm = y[..., :2] - y[..., 2:4]
        guide = ((arm + bearing * 21.0).norm(dim=-1) - 26.0).clamp_min(0.0)
        late = self.times - self.left.clamp(1.0, self.h)
        weight = (1.0 - late).clamp(0.0, 1.0)
        if "rushcost" in flags:
            q = (
                0.57 * combined
                + 4.9 * (gap - 0.92).clamp_min(0.0)
                + 3.4 * over
                + 0.12 * guide
                + 0.22 * over.cumsum(-1)
            )
            gain = (1.20 - gap).clamp(0.0, 0.48) * 24.0
            total = q - gain + 1.45 * self.times + 0.06 * move + late.clamp_min(0.0) * 16.0
            return total.amin(-1) + 0.52 * (q * weight).sum(-1) / weight.sum()

        reach = (arm + bearing * 24.0).abs().amax(-1)
        forward = (arm * bearing).sum(-1)
        pressure = ((reach - 18.0).clamp_min(0.0) + 0.32 * (forward + 3.0).clamp_min(0.0)) * (
            dist / 32.0
        ).clamp_max(1.0)
        raw = 0.54 * gap * 8.4 + 0.46 * combined
        gain = (1.17 - gap).clamp(0.0, 0.46) * 28.0
        wait = 0.075 * guide
        if "side" in flags:
            wait = 0.23 * pressure
        if "debt" in flags:
            # Progress is valuable when even a fair approach and straight
            # transport at full speed nearly exhaust the remaining budget.
            drift = (shift.abs().amax(-1) - 6.0).clamp_min(0.0)
            remaining = (self.left - self.times).clamp_min(0.0)
            turn = (angle - 0.33).clamp_min(0.0) * 16.5
            travel = drift + 0.54 * turn + 0.61 * pressure
            shortage = (travel - remaining * 15.8).clamp_min(0.0)
            wait = wait + 0.53 * shortage + 0.09 * pressure
        q = raw - gain + 3.1 * over + wait + 0.21 * over.cumsum(-1)
        moved = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
        idle = (1.0 - moved / 12.0).clamp_min(0.0).cumsum(-1)
        k = 2.8 if "now" in flags else 1.13
        early = 1.8 if "now" in flags else 0.64
        delay = 12.0 if "soft" in flags else 23.0
        total = q + k * self.times + 0.055 * move + late.clamp_min(0.0) * delay + early * idle
        if "close" in flags:
            stop = (gap - 1.0).clamp_min(0.0)
            total = total - (1.0 - stop).clamp_min(0.0) * 11.0
        return total.amin(-1) + 0.33 * (q * weight).sum(-1) / weight.sum()

    def __call__(self, x, g, warm, scale):
        if "project" not in self.options:
            return super().__call__(x, g, warm, scale)
        fresh = self.approach(x, g, 3 * self.n // 4)
        saved = self.perturb(warm, self.n // 4, self.jitter * 1.4)
        a = torch.cat([fresh, saved], 1)
        keep, states, r, J = linearize(self, x, g, a, scale)
        plans = self.perturb(keep, self.n, self.jitter)
        if "branch" in self.options:
            plans = self.split(x, g, keep, states, plans)
        amount = 48 if "branch" in self.options else 112
        plans = adjust(self, keep, plans, r, J, amount, improve="once" not in self.options)
        best = self.cost(x, g, plans, scale).topk(self.keep, 1, largest=False)
        return pick(plans, best.indices), best.values[:, 0]


@torch.no_grad()
def extended(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Planner(policy.model, options, method)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
