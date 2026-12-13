"""Shared student for a control, direct outcome training and Branch JEPA."""

from __future__ import annotations

import torch
from torch import nn

from .features import observed

INPUTS = 285
DEPTH = 40
WIDTH = 192


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + 0.5 * self.net(x)


class Choice(nn.Module):
    """One candidate at a time. No privileged signal enters this network."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(INPUTS))
        self.register_buffer("spread", torch.ones(INPUTS))
        self.hidden = nn.Sequential(
            nn.Linear(INPUTS, WIDTH),
            nn.SiLU(),
            Layer(WIDTH),
            Layer(WIDTH),
            Layer(WIDTH),
            nn.LayerNorm(WIDTH),
        )
        self.code = nn.Linear(WIDTH, DEPTH)
        self.head = nn.Sequential(nn.Linear(DEPTH, 96), nn.SiLU(), nn.Linear(96, 13))

    @torch.no_grad()
    def calibrate(self, x):
        scale, mean = torch.std_mean(x, dim=0)
        self.center.copy_(mean)
        self.spread.copy_(scale.clamp_min(0.18))

    def forward(self, x):
        h = self.hidden(((x - self.center) / self.spread).clamp(-7.0, 7.0))
        z = self.code(h)
        t = self.head(z)
        return z, t[..., :4], t[..., 4:8], t[..., 8:]

    def decide(self, x, g, boxes, origin, plans, y):
        return self(observed(x, g, boxes, origin, plans, y))
