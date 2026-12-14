"""Compact location-sensitive summaries of a rectangular token stream.

Read a shared pooling result and three linear summaries of the tokens before
slot compression. Horizontal and vertical coordinates are standardized within
the observed grid. A sequence uses one row. The coefficients contain no robot
or object positions.
"""

from __future__ import annotations

import torch
from torch import Tensor


def coordinates(rows: int, columns: int, *, device=None, dtype=torch.float32) -> Tensor:
    """Return [rows * columns, 2] grid coordinates in raster order."""
    if any(type(v) is not int or v <= 0 for v in (rows, columns)):
        raise ValueError("Positive integer grid dimensions required")
    y, x = torch.meshgrid(
        torch.arange(rows, device=device), torch.arange(columns, device=device), indexing="ij"
    )
    return torch.stack((x.flatten(), y.flatten()), -1).to(dtype)


def moments(tokens: Tensor, valid: Tensor, locations: Tensor) -> Tensor:
    """Return the mean and two first moments. Missing positions contribute zero."""
    if (
        tokens.ndim != 3
        or valid.shape != tokens.shape[:2]
        or locations.shape != (tokens.size(1), 2)
        or not tokens.is_floating_point()
        or valid.dtype != torch.bool
    ):
        raise ValueError("Use batched tokens, a Boolean availability mask and two coordinates")
    if tokens.dtype in (torch.float16, torch.bfloat16):
        tokens = tokens.float()
    count = valid.sum(1, keepdim=True).unsqueeze(-1).clamp_min(1)
    coords = locations.to(tokens)[None].expand(len(tokens), -1, -1)
    mask = valid.unsqueeze(-1)
    center = coords.masked_fill(~mask, 0).sum(1, keepdim=True) / count
    x = (coords - center).masked_fill(~mask, 0)
    scale = (x.square().sum(1, keepdim=True) / count).clamp_min(1e-8).sqrt()
    c = x / scale
    weight = torch.cat((mask.to(tokens), c), -1)
    return weight.transpose(1, 2) @ tokens.masked_fill(~mask, 0) / count


def summarize(slots: Tensor, tokens: Tensor, valid: Tensor, locations: Tensor) -> Tensor:
    """The downstream function is shared across text, vision, audio and controls."""
    if (
        slots.ndim != 3
        or tokens.ndim != 3
        or not slots.size(1)
        or slots.size(0) != tokens.size(0)
        or slots.shape[-1] != tokens.shape[-1]
    ):
        raise ValueError("One nonempty set of slots per token sequence with the same width")
    return torch.cat((slots.mean(1), moments(tokens, valid, locations).flatten(1)), 1)
