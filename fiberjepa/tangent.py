"""Fit corrections transverse to frequently observed effects of movement."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def attenuator(samples: Tensor, ridge: float) -> Tensor:
    """Return ridge * (mean(X.T X) + ridge I)^-1.

    The rows of X are displacements in the frozen features, with an optional
    constant column for affine effects. The filter is continuous and symmetric.
    A direction of empirical second moment v retains ridge / (ridge + v).
    """
    if (
        samples.ndim != 2
        or min(samples.shape) < 1
        or not samples.is_floating_point()
        or not (0 < ridge < math.inf)
    ):
        raise ValueError("Expected a nonempty real matrix and positive ridge")
    x = samples.double()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite displacement")
    eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    return torch.linalg.solve((x.T @ x) / (len(x) * ridge) + eye, eye).to(samples.dtype)


def homogeneous(x: Tensor) -> Tensor:
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


class Transverse(nn.Module):
    """A linear moment map plus a low-rank, gated residual in learned features.

    The filter folds into one affine matrix at export. All inputs use the
    same function. A pair of images is represented by subtracting outputs.
    """

    def __init__(self, width: int = 768, hidden: int = 32, raw: int = 9, axes: int = 2):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (width, hidden, raw, axes)):
            raise ValueError("Expected positive widths")
        self.width, self.raw = width, raw
        self.register_buffer("base", torch.zeros(raw + 1, axes))
        self.residual = nn.Linear(width + 1, hidden, bias=False)
        self.gate = nn.Linear(width + 1, hidden, bias=False)
        self.out = nn.Linear(hidden, axes, bias=False)

    def forward(self, x: Tensor, filtered: Tensor | None = None):
        if x.ndim < 1 or x.size(-1) != self.width + self.raw or not x.is_floating_point():
            raise ValueError("Bad observation width or dtype")
        z, r = x.split((self.width, self.raw), dim=-1)
        h = homogeneous(z)
        if filtered is not None and h.shape != filtered.shape:
            raise ValueError("Mismatched filtered features")
        u = self.residual(h if filtered is None else filtered)
        return homogeneous(r) @ self.base + self.out(u * torch.sigmoid(self.gate(h)))

    def between(self, start: Tensor, end: Tensor) -> Tensor:
        return self(end) - self(start)

    @torch.no_grad()
    def fold(self, projection: Tensor) -> None:
        if projection.shape != (self.width + 1, self.width + 1):
            raise ValueError("Bad filter width")
        w = self.residual.weight
        w.copy_(w @ projection.to(w).T)
