"""Integrate a field before and after a change and recover a shared displacement.

The first moment of a translated, mass-preserving field changes by total
mass times translation. Static components cancel when the two moments are
subtracted. Cropping, deformation and illumination changes can break this
relation. It is a feature of the observation, never a simulator query.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def integrals(field: Tensor, *, permutation: Tensor | None = None) -> Tensor:
    """Mean and two first moments on a grid or time row with 1 to 3 channels.

    Use [batch, rows, columns, channels] in sensor units scaled to about one.
    A one-channel field fills three identical channels. A pair is extended by
    its mean. Columns increase to the right and rows increase down. Rescaling
    increases the weight of small changes in higher resolution observations.
    """
    if (
        field.ndim != 4
        or min(field.shape[1:]) < 1
        or field.size(-1) > 3
        or not field.is_floating_point()
    ):
        raise ValueError("Expected a floating grid with 1 to 3 channels")
    if field.dtype in (torch.float16, torch.bfloat16):
        field = field.float()
    b, h, w, k = field.shape
    x = field.reshape(b, h * w, k)

    def axis(n):
        return torch.linspace(-1, 1, n, dtype=x.dtype, device=x.device) if n > 1 else x.new_zeros(1)

    yloc, xloc = torch.meshgrid(axis(h), axis(w), indexing="ij")
    grid = torch.stack([xloc, yloc], -1).reshape(h * w, 2)
    if permutation is not None:
        if (
            permutation.shape != (h * w,)
            or permutation.dtype != torch.long
            or not torch.equal(
                permutation.sort().values, torch.arange(h * w, device=permutation.device)
            )
        ):
            raise ValueError("Expected a permutation of the grid")
        grid = grid[permutation]
    mean = x.mean(1, keepdim=True)
    slope = ((x - mean).transpose(1, 2) @ grid) * (math.sqrt(min(h, w) / (h * w)))
    v = torch.cat((mean.transpose(1, 2), slope), 2)
    return torch.cat((v, v.mean(1, keepdim=True).expand(-1, 3 - k, -1)), 1).reshape(b, 9)


def fit_map(
    x: Tensor,
    y: Tensor,
    counts: tuple[int, ...],
    *,
    ridge: float = 1e-4,
    beta: float = 0.05,
    steps: int = 8,
):
    """Robustly fit a common map to blocks of constraints with equal total weight.

    Each row is either a feature or a difference between features. Solve one
    convex linear system per IRLS iteration. The targets can be motor commands,
    known word directions, or zero for paired observations.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or not x.is_floating_point()
        or not y.is_floating_point()
        or len(x) != len(y)
        or x.device != y.device
        or not counts
        or any(type(i) is not int or i < 1 for i in counts)
        or sum(counts) != len(x)
        or min(x.shape[1], y.shape[1]) < 1
        or not (0 < ridge < math.inf and 0 < beta < math.inf)
        or type(steps) is not int
        or steps < 1
    ):
        raise ValueError("Invalid paired measurements, group sizes or regression settings")
    x, y = x.double(), y.double()
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Use finite constraints")
    mass = torch.cat([x.new_full((n,), 1.0 / n) for n in counts])
    penalty = torch.eye(x.size(-1), device=x.device, dtype=x.dtype) * ridge
    w = mass
    trace = []
    for _ in range(steps):
        design = x.T * w
        coef = torch.linalg.solve(design @ x + penalty, design @ y)
        err = (x @ coef - y).norm(dim=1)
        scale = torch.sqrt(1.0 + (err / beta).square())
        w = mass / scale
        cost = beta**2 * ((scale - 1) * mass).sum() + 0.5 * ridge * coef.square().sum()
        trace.append(torch.stack([cost, *(v.mean() for v in err.split(counts))]))
    return coef, torch.stack(trace)
