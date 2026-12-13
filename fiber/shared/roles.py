"""Identify directly and indirectly moving parts from learned visual attention."""

from __future__ import annotations

import torch
from torch import nn

from fiber.neural import mlp

from .color import N
from .model import D
from .parts import FEATURES

LAGS = 3
STATIC = 2 * N


def appearance(y):
    return torch.cat((y[..., 0] / 8, y[..., 3]), -1)


def unit_angle(z):
    return torch.stack((z.cos(), z.sin()), -1)


def orientation(x):
    """Use the more precise third harmonic, resolving its ambiguity with the first."""

    def phase(q):
        return torch.atan2(q[..., 1], q[..., 0])

    first, third = phase(x[..., 8:10]), phase(x[..., 6:8])
    residual = third - 3 * first
    correction = torch.atan2(residual.sin(), residual.cos()) / 3
    return unit_angle(first + correction)


def choose(parts, indices):
    """Track the same pair of colors through a sequence."""
    b, n = parts.shape[:2]
    keep = indices[:, None, :, None].expand(b, n, 2, FEATURES)
    return parts.gather(2, keep)


def pose(pair):
    direct, other = pair.unbind(-2)
    return torch.cat((direct[..., 1:3], other[..., 1:3], orientation(other)), -1)


def tapped(history, bank):
    """Design matrix with one row per command, newest control first."""
    u = torch.cat((history[..., -LAGS + 1 :, :], bank), -2)
    return torch.cat(
        [u[..., LAGS - 1 - i : LAGS - 1 - i + bank.shape[-2], :] for i in range(LAGS)], -1
    )


class Roles(nn.Module):
    """Attention, shared linear response basis and reliability estimate."""

    def __init__(self):
        super().__init__()
        self.attention = mlp(STATIC, 128, 2 * N)
        self.calibration = nn.Linear(N, LAGS * D * 2, bias=False)
        self.trust = mlp(STATIC, 96, 1)

    def logits(self, parts):
        return self.attention(appearance(parts)).float().unflatten(-1, (2, N))

    def identify(self, parts):
        scores = self.logits(parts)
        first = scores[:, 0].argmax(-1)
        m = torch.arange(N, device=parts.device)[None] == first[:, None]
        second = scores[:, 1].masked_fill(m, -torch.inf).argmax(-1)
        return torch.stack((first, second), 1)

    def basis(self, parts):
        return (self.logits(parts)[:, 0] * 3).softmax(-1)

    def kernel(self, parts):
        return self.calibration(self.basis(parts)).float().unflatten(-1, (LAGS * D, 2))

    def confidence(self, parts):
        return self.trust(appearance(parts)).float().sigmoid().squeeze(-1)
