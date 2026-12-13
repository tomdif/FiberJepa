"""Learn a distribution of detours directly in normalized image coordinates.

A rotation places the indirect region in a common frame. The zeroth cosine
mode is omitted so a proposed path contributes no net movement of its own.
The existing inverse model specifies the endpoint. The same condition,
coefficients and response map apply to every task.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .shared.interaction import rotate_back
from .shared.parts import product


def basis(n, k, device):
    # Orthonormal cosine modes with zero time average. At short horizons
    # there are fewer independent modes than there are model outputs.
    freq = torch.arange(1, min(n, k + 1), dtype=torch.float32, device=device)[:, None]
    phase = (torch.arange(n, dtype=torch.float32, device=device) + 0.5) * (torch.pi / n)
    return torch.cos(freq * phase) * math.sqrt(2 / n)


def condition(state, goal, recent, scale, ratio, n):
    a, p, r = state.chunk(3, -1)
    b, q, s = goal.chunk(3, -1)
    size = scale.clamp(0.07, 0.5)

    def local(v):
        return rotate_back(v, r)

    return torch.cat(
        (
            local(a - p) / (size * 2),
            local(b - q) / (size * 2),
            local(q - p) / (size * 2),
            local(s),
            local(recent) * 4 / size,
            n / 50.0,
            ratio.clamp(0, 2),
        ),
        dim=-1,
    ).clamp(-6, 6)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.fn(x)


class PathPrior(nn.Module):
    def __init__(self, k=10, width=256, depth=4):
        super().__init__()
        self.config = dict(k=k, width=width, depth=depth)
        self.k = k
        self.register_buffer("scale", torch.ones(k, 1))
        self.register_buffer("frequency", torch.arange(1, 5, dtype=torch.float32) * torch.pi)
        self.register_buffer(
            "reflect",
            torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0]),
        )
        self.embedding = nn.Sequential(nn.Linear(12, 128), nn.SiLU(), nn.Linear(128, 96))
        self.net = nn.Sequential(
            nn.Linear(96 + 9 + 2 * k, width),
            *[Block(width) for _ in range(depth)],
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 2 * k),
        )

    def update(self, context, x, t):
        times = t * self.frequency
        features = torch.cat((context, x.flatten(-2), t, times.sin(), times.cos()), -1)
        return self.net(features).float().reshape_as(x)

    def objective(self, ctx, target, weight):
        flip = torch.rand_like(weight) < 0.5
        ctx = torch.where(flip, self.reflect * ctx, ctx)
        tar = torch.where(flip[..., None], target * self.reflect[:2], target)
        tar = (tar / self.scale).clamp(-8, 8)
        ctx = ctx + torch.randn_like(ctx) * 0.007
        ctx[:, 8:10] = ctx[:, 8:10] * (torch.rand_like(weight) > 0.30)
        noise = torch.randn_like(tar)
        t = torch.rand_like(weight)
        error = (
            self.update(self.embedding(ctx), torch.lerp(noise, tar, t[..., None]), t) + noise - tar
        )
        average = error.square().mean((-1, -2), keepdim=False)[:, None]
        return (average * weight).sum() / weight.sum().clamp_min(1e-5)

    def sample(self, view, history, n, draw, length, steps=6):
        b, count = len(view.state), len(draw)

        def expand(x):
            return x[:, None].expand(b, count, -1)

        size = view.context[:, :1].clamp(0.07, 0.5)
        kernel = view.kernel.reshape(b, 3, 5, 2).sum(1)
        recent = (history[:, -1:] @ kernel).squeeze(1)
        ctx = condition(
            expand(view.state),
            expand(view.goal),
            expand(recent),
            expand(size),
            expand(view.context[:, 1:2]),
            length[None, :, None].expand(b, -1, -1),
        )
        context = self.embedding(ctx)
        x = draw[None].expand(b, -1, -1, -1)
        for i in range(steps):
            t = context.new_full((b, count, 1), i / steps)
            x = x + self.update(context, x, t) / steps
        rotated = product(x * self.scale, view.state[:, None, None, 4:6]) * size[:, None, None]
        modes = basis(n, self.k, x.device)
        displacement = modes.T @ rotated[:, :, : len(modes)] * math.sqrt(25.0 / n)
        return displacement @ view.back[:, None]
