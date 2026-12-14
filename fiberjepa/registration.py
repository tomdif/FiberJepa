"""Small integer camera translations estimated from the observed grids alone."""

from __future__ import annotations

import torch
from torch import Tensor


def stabilize(frames: Tensor, radius: int = 3) -> tuple[Tensor, Tensor]:
    """Align the second frame to the first, retaining the full input dimensions.

    Pick the integer translation with minimum overlap-averaged capped absolute
    difference. Keep zero if the improvement is less than one quarter. Pixels
    lost at an edge are filled from the first frame (no evidence of change).
    Inputs are [batch, 2, rows, columns, channels], in unit intensity scale.
    """
    if (
        frames.ndim != 5
        or min(frames.shape) < 1
        or frames.shape[1] != 2
        or not frames.is_floating_point()
        or type(radius) is not int
        or not 0 <= radius < min(frames.shape[2:4])
    ):
        raise ValueError("Expected a pair of real grids and a valid radius")
    if not torch.isfinite(frames).all():
        raise ValueError("Nonfinite data")
    n, _, h, w, _ = frames.shape
    first, second = frames.unbind(1)

    def region(m, i):
        return slice(max(0, -i), min(m, m - i))

    shifts = sorted(
        ((i, j) for i in range(-radius, radius + 1) for j in range(-radius, radius + 1)),
        key=lambda p: p[0] ** 2 + p[1] ** 2,
    )

    def score(i, j):
        diff = first[:, region(h, i), region(w, j)] - second[:, region(h, -i), region(w, -j)]
        return diff.abs().clamp_max(0.08).float().mean((1, 2, 3))

    cost = torch.stack([score(*s) for s in shifts], dim=1)
    low, index = cost.min(1)
    sel = torch.where(low < cost[:, 0] * 0.75, index, 0)
    motion = torch.tensor(shifts, device=frames.device)[sel]
    batch = torch.arange(n, device=frames.device)
    rows = torch.arange(h, device=frames.device)[None] + motion[:, :1]
    cols = torch.arange(w, device=frames.device)[None] + motion[:, 1:]
    ok = ((rows >= 0) & (rows < h))[:, :, None] & ((cols >= 0) & (cols < w))[:, None, :]
    sampled = second[
        batch[:, None, None], rows.clamp(0, h - 1)[:, :, None], cols.clamp(0, w - 1)[:, None, :]
    ]
    new = torch.where(ok[..., None], sampled, first)
    return torch.stack((first, new), 1), motion
