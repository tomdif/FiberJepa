"""A local coordinate system for the pusher in a frozen JEPA embedding."""

from __future__ import annotations

import hashlib

import torch
from torch import nn


def key(wm):
    """Identify the pretrained encoder by its weights, without reading benchmark metadata."""
    h = hashlib.sha256()
    for p in wm.encoder.parameters():
        h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Chart(nn.Module):
    """Read a position, then lift its measured discrepancy into visual feature space.

    The two axes depend on the image and vary across the learned representation.
    Coordinates are standardized against the optional training split. The map is
    the identity for forecasts consistent with the measured actuator forecast.
    """

    def __init__(self, dim=384, hidden=192):
        super().__init__()
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("prior", torch.zeros((1, 2, 2)))
        self.read = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        self.linear = nn.Linear(dim, 2)
        self.axes = nn.Sequential(
            nn.Linear(dim + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * dim),
        )

    def decode(self, z):
        x = (z - self.center) / self.scale
        return self.linear(x) + self.read(x)

    def forward(self, z, position):
        x = (z - self.center) / self.scale
        q = self.decode(z)
        discrepancy = (position - 256.0) / 150.0 - q
        batch = self.axes(torch.cat([x, q], -1))
        basis = batch.reshape(*z.shape[:-1], 2, z.shape[-1])
        delta = (discrepancy[..., None] * basis).sum(-2)
        return z + delta * self.scale
