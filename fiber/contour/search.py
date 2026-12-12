"""Bounded waypoint inversion and motion scoring with an entry deadline."""

import torch

from fiber.pro.model import rot
from fiber.pro.search import ArcSearch, error, unit

METHODS = ("fiber", "static", "chord", "smooth")


def accelerate(start, points, times):
    """Request earlier contact along the original piecewise-linear path."""
    want = times * 1.51
    h = points.shape[-2]
    i = want.long().clamp(1, h)
    extended = torch.cat([start[:, None, None, :].expand(-1, points.shape[1], 1, -1), points], 2)
    return torch.lerp(extended[:, :, i], extended[:, :, (i + 1).clamp_max(h)], (want - i)[:, None])


def bounded(actions):
    """Pass clipped action residuals to later steps in order of increasing lag.

    This is an approximate correction. Neither command clipping nor contact
    with the object is guaranteed to preserve the intended free endpoint.
    """
    a = actions
    u = a.clamp(-1.0, 1.0)
    for lag in (1, 2, 4):
        carry = a - u
        a = u + torch.nn.functional.pad(carry[:, :, :-lag], (0, 0, lag, 0))
        u = a.clamp(-1.0, 1.0)
    return u


class DeadlineSearch(ArcSearch):
    """Score two rounds of 192 candidates each with a common 14-step model."""

    def __init__(self, model, method="fiber", fast=True):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__(model, jitter=0.37 if fast else 0.205)
        self.method = method
        self.fast = fast
        self.left = torch.tensor(16.0, device=self.device)
        self.steady = torch.linalg.inv(model.kernel[:3].sum(0))

    def approach(self, x, g, count):
        # The initial alternatives consume identical random streams. Only
        # the 144 named candidates and 48 warm variants are rolled out.
        if self.method == "smooth":
            torch.rand(len(x), count, 14, device=self.device)
            r = torch.randn(len(x), count, 2, 7, device=self.device)
            return (
                (0.40 * r[..., :1] + 0.42 * r[..., 1:] @ self.basis)
                .transpose(-1, -2)
                .clamp(-1.0, 1.0)
            )
        proposals = super().approach(x, g, count)
        torch.randn(len(x), count, 2, 7, device=self.device)
        if self.method == "chord":
            prefix = proposals[..., :-2, :]
            flat = prefix.mean(-2, keepdim=True).expand_as(prefix)
            return torch.cat([flat, proposals[..., -2:, :]], -2)
        return proposals

    def commands(self, x, points):
        if self.fast:
            points = accelerate(x[:, :2], points, self.times)
        if self.method == "static":
            start = x[:, None, None, :2].expand(-1, points.shape[1], 1, -1)
            return (torch.diff(points, dim=-2, prepend=start) @ self.steady).clamp(-1.0, 1.0)
        if not self.fast:
            return super().commands(x, points)
        h = x[:, None, 6:10].expand(-1, points.shape[1], -1)
        phases = torch.cat([(points - x[:, None, None, :2]).flatten(-2), h], -1)
        return bounded((phases @ self.affine).unflatten(-1, (self.h, 2)))

    def cost(self, x, g, a, scale):
        b, n = a.shape[:2]
        start = x[:, None].expand(-1, n, -1)
        y = self.m.rollout(start.flatten(0, 1), a.flatten(0, 1)).view(b, n, self.h, -1)
        dist, angle = error(y, g[:, None, None])
        closer = torch.maximum(dist / 8.45, angle / 0.337)
        corners = y[..., None, 2:4] + rot(self.m.rim.view(b, n, 1, 6, 2), y[..., None, 4:6])
        over = ((corners - 111.5).abs().amax((-1, -2)) - 109.4).clamp_min_(0.0)
        desired = y[..., 2:4] - unit(g[:, None, None, 2:4] - y[..., 2:4]) * 21.0
        side = (y[..., :2] - desired).norm(dim=-1)
        guide = (side - 26.0).clamp_min_(0.0)
        motion = y[..., 12:14].norm(dim=-1) + 20.0 * y[..., 14].abs()
        if not self.fast:
            # Original Pro objective, allowing for the per-episode rim.
            metric = (dist.square() + (angle * scale[:, None, None]).square()).sqrt()
            success = (1.15 - closer).clamp(0.0, 0.42) * 16.0
            v = metric - success + 3.4 * over + 0.06 * guide
            penalty = (0.05 * a.square().sum(-1) + 0.27 * over).cumsum(-1)
            total = v + penalty + 0.16 * self.times + 0.10 * motion
            return total.amin(-1) + 0.16 * v.mean(-1) + 0.07 * guide[..., -1]

        # A plan needs both translation and orientation inside tolerance.
        # A small slack allows for pixel noise when braking.
        left = self.left.clamp(1.0, self.h)
        delta = self.times - left
        ratio = (dist / 8.55).square() + (angle / 0.342).square()
        gap = closer * 0.54 + ratio.sqrt() * 0.46
        progress = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
        gapcost = gap * 8.4 - (1.17 - closer).clamp(0.0, 0.46) * 28.0
        quality = gapcost + 3.1 * over + 0.075 * guide + 0.21 * over.cumsum(-1)
        # Charge for a delayed start, including a delayed first contact.
        idle = (1.0 - progress / 12).clamp_min(0.0).cumsum(-1)
        total = (
            quality + self.times * 1.13 + 0.055 * motion + delta.clamp_min(0.0) * 23.0 + idle * 0.64
        )
        weights = (1.0 - delta).clamp(0.0, 1.0)
        return total.amin(-1) + 0.33 * (quality * weights).sum(-1) / weights.sum()
