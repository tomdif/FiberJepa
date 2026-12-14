"""A common representation of measured paths for every observation type.

Project an observation at each time onto pairs of learned coordinates.
Accumulate endpoint differences and oriented areas of their piecewise linear
paths, including time as a coordinate. No future input, next-frame estimate,
task identity or particular sampler is required.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .signals import STREAMS

MODES = ("none", "endpoints", "area")
PAIRS = 32


class Path(NamedTuple):
    first: Tensor
    last: Tensor
    area: Tensor
    seen: Tensor


def wedge(x, y):
    """Selected antisymmetric products, with coordinate zero reserved for the clock."""
    a, b = x[..., 1:].chunk(2, -1)
    c, d = y[..., 1:].chunk(2, -1)
    return torch.cat((x[..., :1] * y[..., 1:] - y[..., :1] * x[..., 1:], a * d - b * c), -1)


def summarize(x, times, valid):
    """Join successive visible observations. A masked gap supplies no intermediate point."""
    b, t, _ = x.shape
    # Use FP32 for differences and area sums, including during mixed precision training.
    point = torch.cat((times.float().unsqueeze(-1), x.float()), -1)
    point = point.masked_fill(~valid[..., None], 0)
    if t == 1:
        p = point[:, 0].clone()
        return Path(p, p, p.new_zeros((b, x.size(-1) * 3 // 2)), valid[:, 0].clone())
    seq = torch.arange(t, device=point.device)[None]
    last = torch.where(valid, seq, 0).cummax(1).values
    first = torch.where(valid, seq, t).amin(1).clamp_max(t - 1)
    batch = torch.arange(b, device=point.device)
    start = point[batch, first]
    end = point[batch, last[:, -1]]
    # Forward-fill only to find the preceding valid point. The first
    # segment ends at the centered origin and has zero cross product.
    chain = point[batch[:, None], last] - start[:, None]
    area = 0.5 * wedge(chain[:, :-1], chain[:, 1:]).sum(1)
    return Path(start, end, area, valid.any(1))


def join(a: Path, b: Path) -> Path:
    """Concatenate chronological blocks, adding the segment between their endpoints."""
    valid = a.seen & b.seen
    offset = b.first - a.first
    change = wedge(a.last - a.first, offset) + wedge(offset, b.last - b.first)
    area = a.area + b.area + 0.5 * change.masked_fill(~valid[:, None], 0)
    return Path(
        torch.where(a.seen[:, None], a.first, b.first),
        torch.where(b.seen[:, None], b.last, a.last),
        area,
        a.seen | b.seen,
    )


def features(path: Path, *, ordered: bool):
    delta = path.last - path.first
    width = delta.size(-1) - 1
    # Normalize the clock area by observed duration. Moving the forecast
    # origin or changing the time unit leaves this term unchanged.
    time, spatial = path.area.split((width, width // 2), dim=-1)
    span = delta[:, :1]
    time = torch.where(span > 0, time / span.clamp_min(1e-8), 0.0)
    if not ordered:
        time = torch.zeros_like(time)
        spatial = torch.zeros_like(spatial)
    return torch.asinh(torch.cat([delta[:, 1:], time, spatial], dim=-1))


class ObservationPaths(nn.Module):
    """One local pooling rule and one residual for all sensor histories."""

    def __init__(self, width, slots, mode):
        super().__init__()
        if mode not in ("endpoints", "area"):
            raise ValueError("Unknown path mode")
        self.ordered = mode == "area"
        self.pool = nn.Linear(width, 1, bias=False)
        self.plane = nn.Linear(width, 2 * PAIRS, bias=False)
        self.mix = nn.Parameter(torch.empty(len(STREAMS), slots))
        self.read = nn.Sequential(
            nn.Linear(5 * PAIRS, width, bias=False), nn.SiLU(), nn.Linear(width, width, bias=False)
        )
        nn.init.normal_(self.mix, mean=0.35, std=0.45)
        # Exactly preserve the original model on insertion. Any static
        # projected trajectory always has zero residual, even after training.
        nn.init.zeros_(self.read[-1].weight)

    def append(self, history, name, y, mask, times):
        """Collect one sensor's content before any learned time tag is added."""
        if y.shape[-2] == 1:
            value = y.squeeze(-2)
        else:
            logits = self.pool(y).squeeze(-1).float()
            # All missing rows become zero safely, including in mixed precision.
            weight = logits.masked_fill(~mask, -1e6).softmax(-1).masked_fill(~mask, 0)
            value = (weight.unsqueeze(-1) * y).sum(-2)
        path = summarize(torch.tanh(self.plane(value).float()), times, mask.any(-1))
        history[name] = join(history[name], path) if name in history else path

    def forward(self, slots, history):
        if not history:
            return slots
        keys = [k for k in STREAMS if k in history]
        x = torch.stack([features(history[k], ordered=self.ordered) for k in keys], 1)
        weights = torch.stack([self.mix[STREAMS.index(k)] for k in keys], 1)
        return slots + weights @ self.read(x)
