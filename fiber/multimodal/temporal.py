"""Bounded summaries of irregular numeric histories for the shared slot encoder.

Every numeric stream uses the same transform. No task or source selector is
involved. A single measurement cannot activate this residual.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .signals import CHANNELS, NUMERIC, Samples

WINDOW = 64
TRIPLES = CHANNELS // 3
BANDS = (1, 2, 3, 5, 8, 12, 18, 25, 33)
FEATURES = 10 + len(BANDS) - 1


def append(history, name: str, data: Samples):
    """Keep only the last WINDOW time slots, including gaps, per sensor."""
    if history is None or name not in NUMERIC:
        return
    tail = slice(-WINDOW, None)
    mask = data.channels[:, tail]
    time = data.times[:, tail, None].masked_fill(~mask.any(-1, keepdim=True), 0)
    x = torch.cat((data.values[:, tail], mask.float(), time), -1)
    if name in history:
        x = torch.cat((history[name], x), 1)
    # Never retain a view into an arbitrarily long input block.
    history[name] = x[:, tail].clone()


def channels(values, present):
    """Augment scalar readings with norms of complete consecutive triples."""
    triples = values[..., : 3 * TRIPLES].unflatten(-1, (TRIPLES, 3))
    good = present[..., : 3 * TRIPLES].unflatten(-1, (TRIPLES, 3)).all(-1)
    length = torch.linalg.vector_norm(triples, dim=-1).masked_fill(~good, 0)
    return torch.cat((values, length), -1), torch.cat((present, good), -1)


def frequencies():
    bins = torch.arange(1, WINDOW // 2 + 1, dtype=torch.float32)
    width = torch.tensor(BANDS, dtype=torch.float32)
    blend = ((width[:-1] <= bins[:, None]) & (bins[:, None] < width[1:])).float()
    return bins * (math.tau / WINDOW), blend / blend.sum(0)


def statistics(trace, omega, bands):
    """Masked levels, interval rates and harmonic power on a fixed time grid.

    The harmonic argument uses each observation time directly. Masked
    entries contribute no mass, and equal timestamps produce no rate.
    """
    x, mask, t = trace.float().split([CHANNELS, CHANNELS, 1], -1)
    mask = mask.bool()
    x, valid = channels(x.masked_fill(~mask, 0).clamp(-32, 32), mask)
    t = t.masked_fill(~valid.any(-1, keepdim=True), 0)
    count = valid.sum(1).float()
    den = count.clamp_min(1)
    mean = x.sum(1) / den
    centered = (x - mean[:, None]).masked_fill(~valid, 0)
    spread = (centered.square().sum(1) / den + 1e-8).sqrt()
    low = centered.masked_fill(~valid, 128).amin(1)
    high = centered.masked_fill(~valid, -128).amax(1)
    elapsed = t.clamp(-1e6, 0)
    span = (
        elapsed.masked_fill(~valid, -1e6).amax(1) - elapsed.masked_fill(~valid, 0).amin(1)
    ).clamp_min(0)
    dt = t[:, 1:] - t[:, :-1]
    seen = valid[:, 1:] & valid[:, :-1] & (dt > 0)
    rate = ((x[:, 1:] - x[:, :-1]) / dt.clamp_min(1e-4)).masked_fill(~seen, 0).clamp(-32, 32)
    n = seen.sum(1).float().clamp_min(1)
    levels = torch.stack(
        (
            mean,
            spread,
            low,
            high,
            centered[:, -1],
            rate.sum(1) / n,
            rate.abs().sum(1) / n,
            (rate.square().sum(1) / n + 1e-8).sqrt(),
            count / WINDOW,
            span.log1p() / math.log1p(WINDOW),
        ),
        -1,
    )
    # A non-uniform discrete Fourier projection, with no zero-valued samples
    # imputed into the mean. Band weights sum to one within each band.
    phase = t.remainder(WINDOW) * omega
    basis = torch.cat((phase.cos(), phase.sin()), -1)
    a, b = (centered.transpose(1, 2) @ basis).chunk(2, -1)
    power = ((a.square() + b.square()) @ bands) / den.unsqueeze(-1)
    features = torch.cat(((levels * 2).asinh(), (power * 8).log1p()), -1)
    active = (count >= 2) & (span > 0)
    return features.masked_fill(~active.unsqueeze(-1), 0), active.any(-1)


class Temporal(nn.Module):
    """A shared, initially zero residual distributed across scene slots."""

    def __init__(self, width, slots):
        super().__init__()
        omega, bands = frequencies()
        self.register_buffer("omega", omega, persistent=False)
        self.register_buffer("bands", bands, persistent=False)
        self.encode = nn.Sequential(
            nn.Linear((CHANNELS + TRIPLES) * FEATURES, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.Linear(width, width, bias=False),
        )
        nn.init.zeros_(self.encode[-1].weight)
        self.routing = nn.Parameter(0.5 + 0.2 * torch.randn(len(NUMERIC), slots))

    def forward(self, slots, history):
        names = [k for k in NUMERIC if k in history and history[k].size(1) > 1]
        if not names:
            return slots
        length = max(history[k].size(1) for k in names)
        trace = torch.cat(
            [F.pad(history[k], (0, 0, length - history[k].size(1), 0)) for k in names], 0
        )
        with torch.autocast(device_type=slots.device.type, enabled=False):
            z, keep = statistics(trace, self.omega.float(), self.bands.float())
        code = self.encode(z.flatten(1)).float().masked_fill(~keep[:, None], 0)
        parts = code.unflatten(0, (len(names), len(slots)))
        gain = torch.stack([self.routing[NUMERIC.index(k)] for k in names]).tanh()
        return slots + (parts[:, :, None, :] * gain[:, None, :, None]).sum(0)
