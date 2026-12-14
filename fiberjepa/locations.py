"""Channel-wise centers of positive and negative evidence on observation grids."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .moments import coordinates


def centers(x: Tensor, valid: Tensor, rows: int, columns: int, *, gain: float = 2.0) -> Tensor:
    """Read two normalized spatial means per channel without learning a detector.

    Input [batch, tokens, channels] lies on a rectangular grid. Time sequences
    use a single row. The centers use full grid units, with origin at its center.
    A constant channel has no preference and gives zero after centering. Masked
    tokens do not affect the mean, standard deviation or softmax normalization.
    """
    if (
        x.ndim != 3
        or x.shape[1] != rows * columns
        or x.shape[:2] != valid.shape
        or valid.dtype != torch.bool
        or not x.is_floating_point()
        or not 0 < gain < float("inf")
    ):
        raise ValueError("Invalid rectangular token field, mask or gain")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    grid = coordinates(rows, columns, device=x.device, dtype=x.dtype)
    loc = (grid + 0.5) / x.new_tensor([columns, rows]) - 0.5
    mask = valid[..., None]
    n = mask.sum(1, keepdim=True).clamp_min(1)
    mu = x.masked_fill(~mask, 0).sum(1, keepdim=True) / n
    dev = (x - mu).masked_fill(~mask, 0)
    scale = (dev.square().sum(1, keepdim=True) / n).clamp_min(1e-6).sqrt()
    logits = dev * (gain / scale)
    values = torch.cat((logits, -logits), -1)
    # Keep the empty-mask case finite.
    p = values.masked_fill(~mask, torch.finfo(x.dtype).min).softmax(1)
    uniform = mask.to(x) / n
    return ((p - uniform).masked_fill(~mask, 0).transpose(1, 2) @ loc).flatten(1)


def spatial_features(
    maps: Sequence[Tensor], tokens: Tensor, mask: Tensor, *, gain: float = 2.0
) -> Tensor:
    """Use earlier maps from grid encoders or the unpooled one-dimensional sequence."""
    if not maps:
        return centers(tokens, mask, 1, tokens.size(1), gain=gain)
    results = []
    for a in maps:
        if a.ndim != 4 or len(a) != len(tokens):
            raise ValueError("Use batched channel-first maps")
        x = a.flatten(2).transpose(1, 2)
        ok = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        results.append(centers(x, ok, a.size(2), a.size(3), gain=gain))
    return torch.cat(results, -1)
