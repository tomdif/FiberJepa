"""Put two observations in a common contrast coordinate before taking a difference.

The direction of the changing material is estimated from *both* observations.
It is unchanged by swapping the two frames, so reversing the change still
negates the output. A static reference palette can be learned on other pairs.
"""

from __future__ import annotations

import torch
from torch import Tensor


def coordinates(x: Tensor):
    """Estimate a background and one direction of contrast for [B,2,H,W,C].

    The model is one translating source on a mostly stable background. The
    robust center is shared by the two frames. Restrict the contrast estimate
    to large changes, but project the entire grid so that static texture drops
    out when differencing. A static observation returns zero contrast.
    """
    if x.ndim != 5 or x.shape[1] != 2 or min(x.shape) < 1 or not x.is_floating_point():
        raise ValueError("Expected two real channel-last fields per example")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite measurement")
    # Midpoint of the two middle values preserves sign reversal on even grids.
    a = x.flatten(1, 3)
    center = (a.median(1).values - (-a).median(1).values) * 0.5
    v = x - center[:, None, None, None]
    movement = (x[:, 1] - x[:, 0]).norm(dim=-1)
    active = movement > 0.30 * movement.amax((1, 2), keepdim=True)
    strength = v.norm(dim=-1)
    peak = (strength * active[:, None]).amax((1, 2, 3))
    high = (strength >= 0.93 * peak[:, None, None, None]) & active[:, None]
    direction = (v * high.unsqueeze(-1)).sum((1, 2, 3))
    unit = torch.nn.functional.normalize(direction, dim=-1, eps=torch.finfo(x.dtype).eps)
    axis = unit * peak[:, None]
    return center, axis


def encode(x: Tensor):
    """Return scalar grid coordinates, origin and the contrast in original units."""
    b, c = coordinates(x)
    inv = c / c.square().sum(-1, keepdim=True).clamp_min(torch.finfo(b.dtype).eps)
    t = ((x - b[:, None, None, None]) * inv[:, None, None, None]).sum(-1, keepdim=True)
    return t, b, c


def restore(t: Tensor, b: Tensor, c: Tensor):
    """Apply a shared [C] or example-specific [B,C] reference to scalar grids."""
    if (
        t.ndim != 5
        or t.size(1) != 2
        or t.size(-1) != 1
        or b.shape != c.shape
        or b.ndim not in (1, 2)
        or (b.ndim == 2 and b.shape[0] != len(t))
        or not (t.is_floating_point() and b.is_floating_point() and c.is_floating_point())
    ):
        raise ValueError("Invalid scalar field or palette")
    return b.reshape(-1, 1, 1, 1, b.shape[-1]) + t * c.reshape(-1, 1, 1, 1, c.shape[-1])


def moments(t: Tensor):
    """First moment of a contrast change, in relative horizontal and vertical units."""
    if (
        t.ndim != 5
        or t.size(1) != 2
        or t.size(-1) != 1
        or min(t.shape) < 1
        or not t.is_floating_point()
    ):
        raise ValueError("Expected a pair of scalar grids")
    from .integral import integrals

    return integrals(t[:, 1] - t[:, 0])[:, 1:3]


def calibration(background: Tensor, axis: Tensor):
    """Median palette of all non-static training pairs, with no labels."""
    if (
        background.shape != axis.shape
        or axis.ndim != 2
        or not axis.is_floating_point()
        or not background.is_floating_point()
    ):
        raise ValueError("Expected parallel tables of channel vectors")
    good = axis.norm(dim=-1) > 0
    if not good.any() or not (torch.isfinite(background).all() and torch.isfinite(axis).all()):
        raise ValueError("No valid calibration")
    b = background[good].median(0).values
    c = axis[good].median(0).values
    if not c.norm() > 0:
        raise ValueError("No consistent direction of contrast")
    return b, c
