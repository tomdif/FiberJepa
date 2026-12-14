"""Limit disagreement alerts using a reference batch of synchronized observations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .agreement import Agreement


def _margin(check: Agreement):
    labels, p = check
    if (
        len(labels) < 4
        or labels[0] != "consistent"
        or len(labels) != len(set(labels))
        or not isinstance(p, torch.Tensor)
        or not p.is_floating_point()
        or p.ndim != 2
        or p.size(1) != len(labels)
        or not len(p)
        or not torch.isfinite(p).all()
        or (p < 0).any()
        or not torch.allclose(p.float().sum(1), torch.ones_like(p[:, 0]).float(), rtol=0, atol=2e-6)
    ):
        raise ValueError("Expected a batch of agreement scores for at least three inputs")
    # Preserve an exact tie when two reported probabilities agree.
    x = p.double() if p.device.type != "mps" else p.float()
    logp = x.clamp_min(torch.finfo(x.dtype).tiny).log()
    bad, index = logp[:, 1:].max(1)
    return bad - logp[:, 0], index + 1


@dataclass(frozen=True)
class AgreementReference:
    """One threshold for a fixed predictor, set of visible sensors and operating setting.

    Use independently collected, verified clean examples. Rebuild the reference
    when the model or setup changes. This rule never removes an input and is
    not a guarantee of calibration under distribution shift.
    """

    labels: tuple[str, ...]
    cutoff: float
    count: int
    tail: float

    @classmethod
    @torch.inference_mode()
    def fit(cls, healthy: Agreement, *, tail=0.10):
        if isinstance(tail, bool) or not isinstance(tail, (float, int)) or not 0 < tail < 1:
            raise ValueError("tail must be a probability between zero and one")
        margin, _ = _margin(healthy)
        rank = math.ceil((len(margin) + 1) * (1 - tail))
        if rank > len(margin):
            raise ValueError("Too few healthy observations for that tail")
        cutoff = max(0.0, float(margin.sort().values[rank - 1]))
        return cls(tuple(healthy.labels), cutoff, len(margin), float(tail))

    @torch.inference_mode()
    def decide(self, result: Agreement):
        """Return label indices. Zero means no alert. Break a boundary tie in favor of zero."""
        if tuple(result.labels) != self.labels:
            raise ValueError("Different sensor layout")
        margin, index = _margin(result)
        return torch.where(margin > self.cutoff, index, 0)
