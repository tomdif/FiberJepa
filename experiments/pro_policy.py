"""Alternative initial proposals for the Push-T Pro development study."""

from __future__ import annotations

import torch

from fiber.pro.policy import Packed
from fiber.pro.policy import make_policy as original
from fiber.pro.search import ArcSearch


class Uniform(ArcSearch):
    """Independent uniform commands without addressable waypoints."""

    def approach(self, x, g, count):
        return 2 * torch.rand(len(x), count, self.h, 2, device=self.device) - 1


class Smooth(ArcSearch):
    """Six low-frequency command components plus a constant translation."""

    def approach(self, x, g, count):
        r = torch.randn(len(x), count, 2, 7, device=self.device)
        direction = 0.40 * r[..., :1]
        coeff = 0.42 * r[..., 1:]
        commands = direction + coeff @ self.basis
        return commands.transpose(-1, -2).clamp(-1.0, 1.0)


class Static(ArcSearch):
    """Retain all of the waypoint geometry but ignore inertia when aiming."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.steady = torch.linalg.inv(model.kernel[:3].sum(0))

    def commands(self, x, points):
        start = x[:, None, None, :2].expand(-1, points.shape[1], 1, -1)
        change = torch.diff(points, dim=-2, prepend=start)
        return (change @ self.steady).clamp(-1.0, 1.0)


SEARCHES = dict(uniform=Uniform, smooth=Smooth, static=Static)


@torch.no_grad()
def make_policy(n_envs, device, arg):
    method, options = arg.split(",", 1)
    base = original(n_envs, device, options + ",graph=0")
    previous = base.search
    base.search = SEARCHES[method](
        base.model,
        h=previous.h,
        n=previous.n,
        iters=previous.iters,
        keep=previous.keep,
        scale=previous.scale,
        jitter=previous.jitter,
    )
    base.solver = Packed(base.search, base.solver.chunk, True)
    return base
