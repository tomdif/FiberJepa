"""Blend locally scaled dynamics with the joint predictor's fine-motion estimate.

All sensors and channels share both the prior and the interpolation rule.
An action request, missing channel or goal-conditioned prediction keeps its
original readout. The predicted embedding itself is never modified.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from . import refinement
from .dynamics import WINDOW, ScalarDynamics
from .signals import CHANNELS


class Options(NamedTuple):
    physics: Tensor
    series: Tensor
    details: Tensor
    context: Tensor
    latent: Tensor
    valid: Tensor


def describe(prior, features, corrected, trace, kinds, steps):
    """Build the same interpolation inputs for ordinary and cached training calls."""
    b, n = corrected.shape[:2]
    signal, mask, time = trace[:, :2].split((CHANNELS, CHANNELS, 1), -1)
    seen = mask.bool()
    rows = signal.transpose(2, 3).reshape(-1, WINDOW)
    available = seen.transpose(2, 3).reshape(-1, WINDOW)
    stamp = time.expand_as(signal).transpose(2, 3).reshape(-1, WINDOW)
    profile, scale = prior(rows, available, stamp, steps)
    ix = (kinds == refinement.TOUCH).long()
    predict = profile.reshape(b, 2, CHANNELS, n).permute(0, 3, 1, 2)
    selected = predict[:, torch.arange(n, device=kinds.device), ix]
    level = scale.reshape(b, 2, CHANNELS).index_select(1, ix)
    series = selected * level
    length = seen.sum(2).index_select(1, ix).float()
    age = (-time.expand_as(signal)).masked_fill(~seen, 0).amax(2).index_select(1, ix)
    ratio = corrected / level.clamp_min(1e-4)
    details = torch.stack(
        (
            length / WINDOW,
            length.clamp_min(1).reciprocal(),
            torch.log1p(age.clamp_min(0)) / math.log(WINDOW),
            torch.log(level.clamp(1e-4, 1e4)) * 0.25,
            selected,
            ratio.clamp(-8, 8),
            (selected - ratio).abs().clamp_max(8),
            level.clamp_max(4),
            series.clamp(-4, 4),
            corrected.clamp(-4, 4),
        ),
        -1,
    )
    # The last 16 schema bits identify commanded coordinates.
    has_command = features.context[..., 3 * CHANNELS : 4 * CHANNELS].amax(-1, keepdim=True)
    context = torch.cat((features.context[..., -5:], has_command), -1)
    valid = features.valid & (steps <= 8)[None, :, None]
    return Options(corrected, series, details, context, features.latent, valid)


class Blend(nn.Module):
    """A convex combination, conditioned on one latent and one observed channel."""

    def __init__(self, latent):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(latent + 6, 64), nn.SiLU(), nn.Linear(64, 48))
        self.channel = nn.Linear(10, 48)
        self.logit = nn.Sequential(nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.logit[-1].bias, -2.0)

    def coefficient(self, x: Options):
        query = torch.cat((x.context, x.latent * math.sqrt(x.latent.size(-1))), -1)
        score = self.logit(self.common(query).unsqueeze(-2) + self.channel(x.details))
        return score.squeeze(-1).float().sigmoid().masked_fill(~x.valid, 0)

    def forward(self, x: Options):
        return torch.lerp(x.physics, x.series, self.coefficient(x))


class Adaptive(refinement.Refiner):
    """A single serializable readout. No access to a dataset or benchmark name."""

    def __init__(self, latent, order):
        super().__init__(latent, order, "latent")
        self.statistics = ScalarDynamics()
        self.blend = Blend(latent)

    def features(self, data, trace, kinds, steps):
        return describe(self.statistics, data, super().forward(data), trace, kinds, steps)

    def forward(self, data, trace, kinds, steps):
        return self.blend(self.features(data, trace, kinds, steps))
