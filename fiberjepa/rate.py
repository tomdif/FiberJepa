"""Learn a shared correction for the apparent movement in a sampled observation."""

from __future__ import annotations

import torch
from torch import nn


class Rate(nn.Module):
    """Return how much of a motion occurred in each time interval.

    Input is one normalized array of distances between successive observations.
    The filters have no sensor identity, image pixels, absolute time, command
    labels, action counts, locations, joint data or target location as features.
    """

    def __init__(self):
        super().__init__()
        self.extract = nn.Sequential(
            nn.Conv1d(2, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, padding=4, dilation=2),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, x):
        """x has shape [batch, intervals]. Every row must contain some movement."""
        if x.ndim != 2 or min(x.shape) <= 0 or not x.is_floating_point():
            raise ValueError("Expected a batch of change distributions")
        if not torch.isfinite(x).all() or torch.any(x < 0) or torch.any(x.sum(-1) <= 0):
            raise ValueError("Nonnegative finite change with a positive sum is required")
        arc = x / x.sum(-1, keepdim=True)
        height = x / x.amax(-1, keepdim=True)
        src = torch.stack((arc * x.shape[1], height), dim=1)
        # A bounded correction to the measured increments preserves exact stops.
        gain = 3 * torch.tanh(self.extract(src).squeeze(1) / 3)
        adjusted = arc * torch.exp(gain)
        return adjusted / adjusted.sum(-1, keepdim=True)
