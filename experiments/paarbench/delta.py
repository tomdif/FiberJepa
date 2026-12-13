"""Estimate changes to a visual forecast from the measured present and the action path."""

from __future__ import annotations

import torch
from torch import nn


def history(start, positions, u):
    """One descriptor per prefix of five-command chunks. Positions are predicted."""
    p0, v0 = start.split(2, -1)
    p, v = positions.split(2, -1)
    n = torch.arange(1, p.shape[1] + 1, device=p.device, dtype=p.dtype).view(1, -1, 1)
    offset = (p - p0) / 100.0
    step = offset - torch.cat((torch.zeros_like(offset[:, :1]), offset[:, :-1]), 1)
    arc = step.norm(dim=-1, keepdim=True).cumsum(1) / n
    mean = offset.cumsum(1) / n
    bend = (offset - mean) * 0.8
    # Path integrals distinguish a detour from a direct approach with the same endpoint.
    return torch.cat(
        [
            ((p0 - 256.0) / 150.0).expand_as(p),
            offset,
            v / 300.0,
            (v0 / 300.0).expand_as(p),
            step,
            mean,
            step.abs().cumsum(1) / n,
            arc,
            u.mean(-2),
            bend,
            (n / 5).expand_as(arc),
        ],
        -1,
    ).clamp(-4, 4)


class Delta(nn.Module):
    """Correct the visual change from the measured frame without seeing the goal."""

    def __init__(self, width=256, dim=384):
        super().__init__()
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.scene = nn.Linear(dim, width)
        self.motion = nn.Linear(dim, width, bias=False)
        self.transport = nn.Linear(dim, width, bias=False)
        self.path = nn.Sequential(nn.Linear(20, 128), nn.SiLU(), nn.Linear(128, width))
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(p=0.12),
            nn.Linear(width, dim + 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, current, base, chart, route):
        x = ((current - self.center) / self.scale).clamp(-6, 6)
        dx = ((base - current) / self.scale).clamp(-5, 5)
        dp = ((chart - base) / self.scale).clamp(-5, 5)
        h = self.scene(x) + self.motion(dx) + self.transport(dp) + self.path(route)
        out = self.net(h)
        innovation, gate, retain = torch.split(out, (current.shape[-1], 1, 1), dim=-1)
        # Identity on the existing Chart forecast at initialization. Limit
        # extrapolation when a proposed command departs from training.
        change = 0.90 * innovation.tanh() + gate.tanh() * dp + 0.6 * retain.tanh() * dx
        return chart + self.scale * change
