"""Shared finite impulse response for precise physical forecasts.

The slot decoder chooses a linear combination of learned response kernels.
Small measured changes and command coefficients need not be reconstructed
from a compressed scene. No fitted matrix is specific to a dataset.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .signals import CHANNELS, NUMERIC, Samples

TAPS = 3


def append(history, name: str, data: Samples):
    """Retain three masked samples per numeric stream, even across chunk boundaries."""
    if name not in NUMERIC or history is None:
        return
    c = data.channels[:, -TAPS:]
    time = data.times[:, -TAPS:, None].masked_fill(~c.any(-1, keepdim=True), 0)
    block = torch.cat((data.values[:, -TAPS:], c.float(), time), -1)
    if name in history:
        block = torch.cat((history[name], block), 1)
    # Own the storage. An arbitrarily long input chunk must not stay live.
    history[name] = block[:, -TAPS:].clone()


def taps(history, ref, length=TAPS):
    if history is None:
        return ref.new_empty(len(ref), 0)
    missing = ref.new_zeros(len(ref), length, 2 * CHANNELS + 1)
    return torch.stack(
        [
            F.pad(history[k], (0, 0, length - history[k].size(1), 0)) if k in history else missing
            for k in NUMERIC
        ],
        1,
    )


def features(trace):
    """Last levels and two backward rates. No derivative spans a masked reading."""
    z, mask, t = trace.split([CHANNELS, CHANNELS, 1], -1)
    dt = t[:, :, 1:] - t[:, :, :-1]
    valid = (mask[:, :, 1:] * mask[:, :, :-1]).bool() & (dt > 0)
    rate = ((z[:, :, 1:] - z[:, :, :-1]) / dt.clamp_min(1e-4)).masked_fill(~valid, 0)
    # Outliers from very short sample intervals should not dominate early updates.
    rate = rate.clamp(-4, 4)
    physical = torch.cat((z[:, :2, -1], 2.0 * rate[:, :2].flatten(2)), -1).flatten(1)
    return torch.cat((physical, z[:, 2, -2:].flatten(1)), -1)


class Response(nn.Module):
    def __init__(self, width, order, rank=16):
        super().__init__()
        self.commands = (order + 1) * CHANNELS
        self.kernel = nn.Linear(CHANNELS * 8 + self.commands, rank * CHANNELS, bias=False)
        self.gate = nn.Linear(width, rank)
        # A small but trainable correction at initialization.
        nn.init.normal_(self.kernel.weight, std=0.003)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.zeros_(self.gate.bias)

    def forward(self, q, trace, coeff):
        b, n = q.shape[:2]
        x = features(trace)[:, None].expand(-1, n, -1)
        if coeff is None:
            coeff = x.new_zeros(b, n, self.commands)
        combined = torch.cat((x, coeff), -1)
        values = self.kernel(combined).reshape(b, n, -1, CHANNELS)
        weights = self.gate(q).float().tanh()
        return (values.float() * weights.unsqueeze(-1)).sum(-2)
