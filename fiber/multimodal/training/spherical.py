"""Match independent unit embeddings with no negative pairs.

Adapt the random-projection characteristic function test in LeJEPA to a
fixed unit-sphere representation. The reference distribution has bounded
support and depends on the latent dimension. No fitted auxiliary parameters.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

DIRECTIONS = 64
FREQUENCIES = 8
ALIGN = 4.0
DIVERSITY = 12.0


@lru_cache(maxsize=32)
def reference(width):
    """Cosine expectation of a projection of a uniformly distributed unit vector.

    For U uniform on the unit sphere in R^d and Y=sqrt(d)*U[0],
    E[Y^(2k+2)]/E[Y^(2k)] = d*(2k+1)/(d+2k). Apply the cosine series.
    Frequencies are 0.5, 1.0, ..., 4.0. Odd moments vanish by symmetry.
    """
    if type(width) is not int or width <= 0:
        raise ValueError("Positive latent dimension required")
    nodes = tuple(i / 2 for i in range(1, FREQUENCIES + 1))
    window = [math.exp(-0.5 * t * t) for t in nodes]
    target = []
    for t in nodes:
        terms = [1.0]
        for k in range(48):
            terms.append(terms[-1] * (-width * t * t) / (2 * (k + 1) * (width + 2 * k)))
        target.append(math.fsum(terms))
    return nodes, tuple(target), tuple(w / sum(window) for w in window)


class Spherical:
    """One independent sketch per global batch, shared across the modalities in it."""

    def __init__(self, width, device, seed, *, directions=DIRECTIONS):
        if type(directions) is not int or directions < 1:
            raise ValueError("Positive number of directions required")
        self.nodes, self.target, self.weight = torch.tensor(
            reference(width), device=device, dtype=torch.float32
        )
        gen = torch.Generator(device=device).manual_seed(seed)
        w = torch.randn(width, directions, device=device, dtype=torch.float32, generator=gen)
        self.projection = F.normalize(w, dim=0) * math.sqrt(width)

    def deviation(self, z):
        """Bounded discrepancy across directions and frequencies, in FP32."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            phase = (z.float() @ self.projection).unsqueeze(-1) * self.nodes
            real = phase.cos().mean(0) - self.target
            imag = phase.sin().mean(0)
            return ((real.square() + imag.square()) @ self.weight).mean()

    def __call__(self, x, y, labels=None):
        """Use all target prototypes once for diversity, even when labels repeat.

        The middle statistic is paired cosine similarity. Retrieval accuracy
        is computed with the standard galleries only at evaluation.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            target = y if labels is None else y.index_select(0, labels)
            if x.ndim != 2 or x.shape != target.shape or not len(x):
                raise ValueError("Each query needs one target")
            paired = (x.float() * target.float()).sum(-1).mean()
            spread = 0.5 * (self.deviation(x) + self.deviation(y))
            return ALIGN * (1 - paired) + DIVERSITY * spread, paired, spread
