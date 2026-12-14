"""Streaming diagnostics for representations *within* one sensor and observation type."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Spectrum:
    """Effective dimension and spread answer different questions about collapse.

    variance_fraction is the centered energy divided by total energy.
    effective_rank uses the entropy of the centered covariance eigenvalues.
    A constant vector has rank and variation zero, even when nonzero.
    Mean cosine excludes self pairs and pairs containing zero vectors.
    """

    rows: int
    width: int
    zero_rows: int
    rms: float
    centered_rms: float
    variance_fraction: float
    mean_cosine: float | None
    effective_rank: float
    rank_ceiling: int
    participation_ratio: float
    leading_share: float
    dimensions_90: int


class Moments:
    """Accumulate a centered scatter matrix without retaining input examples.

    Methods use float64 on the CPU. Each independent observation is a row.
    Memory is quadratic in feature width and independent of sample count.
    Keep separate meters for different sensors, layers and pooling rules.
    """

    def __init__(self):
        self.rows = 0
        self.nonzero = 0
        self._mean = torch.empty(0, dtype=torch.float64)
        self._scatter = torch.empty((0, 0), dtype=torch.float64)
        self._direction = torch.empty(0, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: Tensor) -> Moments:
        if x.ndim != 2 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError("Expected a non-empty, real floating matrix of embeddings")
        z = x.detach().to("cpu", torch.float64)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite representation")
        other = Moments()
        other.rows = len(z)
        other._mean = z.mean(0)
        centered = z - other._mean
        other._scatter = centered.T @ centered
        length = torch.linalg.vector_norm(z, dim=1)
        take = length > 0
        other.nonzero = int(take.sum())
        other._direction = (z[take] / length[take, None]).sum(0)
        return self.merge(other)

    @torch.no_grad()
    def merge(self, other: Moments) -> Moments:
        """Include a disjoint shard. The other meter stays independent."""
        if self is other:
            raise ValueError("Cannot merge a meter with itself")
        if not other.rows:
            return self
        if not self.rows:
            self._mean = other._mean.clone()
            self._scatter = other._scatter.clone()
            self._direction = other._direction.clone()
        else:
            if self._mean.shape != other._mean.shape:
                raise ValueError("Inconsistent width")
            count = self.rows + other.rows
            delta = other._mean - self._mean
            self._scatter.add_(other._scatter).addr_(
                delta, delta, alpha=self.rows * other.rows / count
            )
            self._mean.add_(delta, alpha=other.rows / count)
            self._direction.add_(other._direction)
        self.rows += other.rows
        self.nonzero += other.nonzero
        return self

    @torch.no_grad()
    def report(self) -> Spectrum:
        if self.rows < 2:
            raise ValueError("At least two observations are required")
        n = self.rows
        d = len(self._mean)
        variation = float(self._scatter.trace()) / n
        total = variation + float(self._mean.square().sum())
        if not torch.isfinite(torch.tensor(total, dtype=torch.float64)):
            raise ValueError("Energy outside float64 range")
        cos = None
        m = self.nonzero
        if m > 1:
            average = (float(self._direction.square().sum()) - m) / (m * (m - 1))
            cos = max(-1.0, min(1.0, average))
        limit = min(d, n - 1)
        # Treat roundoff of the mean of a repeated non-binary fraction as zero.
        constant = variation <= total * (32 * torch.finfo(torch.float64).eps) ** 2
        rank = participation = peak = 0.0
        count = 0
        if not constant:
            eig = torch.linalg.eigvalsh(self._scatter).flip(0)[:limit].clamp_min(0)
            p = eig / eig.sum()
            rank = min(float(limit), float(torch.exp(-torch.special.xlogy(p, p).sum())))
            participation = min(float(limit), 1 / float(p.square().sum()))
            peak = float(p[0])
            count = 1 + int((p.cumsum(0) < 0.9).sum())
        if constant:
            variation = 0.0
        return Spectrum(
            n,
            d,
            n - m,
            (total / d) ** 0.5,
            (variation / d) ** 0.5,
            variation / total if total else 0.0,
            cos,
            rank,
            limit,
            participation,
            peak,
            count,
        )
