"""A shared prior on the evolution of one measured coordinate.

The same function applies at any sensor position. Compute in local units,
then restore the original units of the observed changes. The parent model
may use additional information, including actual future commands.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

WINDOW = 64
STEPS = (1, 4, 8)
WIDTH = 192


def describe(values: Tensor, seen: Tensor, times: Tensor):
    """Describe a batch of [B,64] scalar histories up to the current reading."""
    v = values.float().masked_fill(~seen, 0)
    t = times.float().masked_fill(~seen, 0)
    last = v[:, -1:]
    count = seen.float().sum(-1, keepdim=True)
    centered = (v - last).masked_fill(~seen, 0)
    mean = centered.sum(-1, keepdim=True) / count.clamp_min(1)
    dev = (centered - mean).masked_fill(~seen, 0)
    variance = dev.square().sum(-1, keepdim=True) / count.clamp_min(1)
    active = (variance > 0) & seen[:, -1:] & (t[:, -1:] == 0)
    # Avoid undefined square-root gradients at zero for a constant coordinate.
    scale = variance.clamp_min(1e-16).sqrt()
    delta = dev[:, 1:] - dev[:, :-1]
    dt = t[:, 1:] - t[:, :-1]
    consecutive = seen[:, 1:] & seen[:, :-1] & (dt > 0)
    rate = (delta / dt.clamp_min(1e-4)).masked_fill(~consecutive, 0)
    speed = (
        (rate.square().sum(-1, keepdim=True) / consecutive.sum(-1, keepdim=True).clamp_min(1))
        .clamp_min(1e-16)
        .sqrt()
    )
    feature = torch.cat(
        (
            (dev / scale).clamp(-8, 8),
            (rate / speed.maximum(scale * 1e-4)).clamp(-8, 8),
            seen.float(),
            (t / WINDOW).clamp(-4, 0),
            (speed / scale).clamp_max(4),
            count / WINDOW,
            (mean / scale).clamp(-8, 8),
        ),
        -1,
    )
    return feature, scale.masked_fill(~active, 0)


class ScalarDynamics(nn.Module):
    """Predict a displacement at any requested horizon with one shared function."""

    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Linear(4 * WINDOW + 2, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU()
        )
        self.step = nn.Linear(4, WIDTH)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, 96), nn.SiLU(), nn.Linear(96, 1))
        nn.init.normal_(self.out[-1].weight, std=0.005)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, values: Tensor, seen: Tensor, times: Tensor, steps: Tensor):
        """Returns a normalized change [B,Q] and a common scale [B,1]."""
        features, scale = describe(values, seen, times)
        h = steps.float()
        clock = torch.stack((h / 8, torch.log1p(h), 1 / (1 + h), (h / 8).square()), -1)
        state = self.read(features)[:, None] + self.step(clock)[None]
        normalized = self.out(state).squeeze(-1).float().clamp(-12, 12)
        return normalized.masked_fill(h[None] == 0, 0), scale

    def changes(self, values: Tensor, seen: Tensor, times: Tensor, steps: Tensor):
        change, scale = self(values, seen, times, steps)
        return change * scale
