"""One small readout for written and spoken requests on a frozen motor system."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tempo import Directions


class Request(nn.Module):
    """Read pace, smoothing and refusal from local evidence and shared memory.

    Each query has access to every valid patch. Readout weights and calibration
    are identical across sensors. The extra feature layout for speech simply
    puts adjacent frequencies at the same time together.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(320))
        self.register_buffer("scale", torch.ones(320))
        self.summary = nn.Sequential(
            nn.Dropout(0.15), nn.Linear(320, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.token = nn.Sequential(
            nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.08)
        )
        self.local = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU(), nn.Conv1d(128, 128, 3, padding=1)
        )
        self.score = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 3))
        self.combine = nn.Sequential(
            nn.LayerNorm(224),
            nn.Dropout(0.14),
            nn.Linear(224, 96),
            nn.GELU(),
            nn.LayerNorm(96),
            nn.Dropout(0.12),
        )
        self.pace = nn.Linear(96, 3)
        self.steady = nn.Linear(96, 2)
        self.stop = nn.Linear(96, 2)
        order = torch.arange(64).view(4, 4, 4).transpose(1, 2).flatten()
        self.register_buffer("order", order)

    @torch.no_grad()
    def calibrate(self, x):
        sd, m = torch.std_mean(x.float().flatten(0, 1), dim=0, correction=0)
        self.center.copy_(m)
        self.scale.copy_(sd.clamp_min(1e-4))

    def forward(self, x, patches, audio):
        t = torch.where(audio[:, None, None], patches[:, self.order], patches)
        visible = t.ne(0).any(-1)
        h = self.token(t.float()) * visible[:, :, None]
        h = h + self.local(h.transpose(1, 2)).transpose(1, 2)
        att = F.softmax(self.score(h).masked_fill(~visible[:, :, None], -1e5), dim=1)
        cues = att.transpose(1, 2) @ h
        gross = self.summary((x - self.center) / self.scale)[:, None].expand(-1, 3, -1)
        z = self.combine(torch.cat([cues, gross], dim=-1))
        return torch.cat([self.pace(z[:, 0]), self.steady(z[:, 1]), self.stop(z[:, 2])], dim=1)


def interpret(values, frame: Directions):
    """Turn a distribution over each field into a continuous point and a refusal flag."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != 7 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected seven finite prediction scores")

    def posterior(x):
        y = np.exp(x - x.max(-1, keepdims=True))
        return y / y.sum(-1, keepdims=True)

    centers = frame.proposals
    pace = posterior(a[..., :3]) @ centers[::2]
    delta = posterior(a[..., 3:5])[..., 1:] * (centers[3] - centers[2])
    return pace + delta, a[..., 6] > a[..., 5]


def edits(logits, frame):
    point, skip = interpret(logits, frame)
    return np.where(skip, 6, frame.choice(point))
