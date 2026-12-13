"""Move commands within an endpoint class without crossing actuator limits."""

from __future__ import annotations

import torch


def rebalance(source, proposal, prefix):
    """Redistribute a bounded perturbation, preserving total command per axis.

    Only the first `prefix` commands can change. If the new sum is too large,
    each selected command gives up a common fraction of its remaining distance
    to -1. If too small, it moves toward +1. The bound holds by convexity. A
    feasible source guarantees enough capacity to balance the difference.

    Any causal FIR of length m has the same cumulative displacement at step
    prefix+m-1 and at every later step, for identical history. This is exact
    in real arithmetic for the free linear response, even with cross-axis
    coupling. Contact dynamics are purposely allowed to separate the routes.
    """
    t = torch.arange(source.shape[-2], device=source.device)
    mask = (t < prefix[..., None])[..., None]
    selected = torch.where(mask, proposal.clamp(-1.0, 1.0), source)
    drift = (selected - source).sum(-2, keepdim=True)
    sign = drift.sign()
    capacity = (1.0 + sign * selected) * mask
    ratio = drift / capacity.sum(-2, keepdim=True).clamp_min(1.0e-12)
    return (selected - ratio.clamp(-1.0, 1.0) * capacity).clamp(-1.0, 1.0)


def early(source, fraction, prefix):
    """Move a fraction of each axis's total impulse earlier along the path."""
    t = torch.arange(source.shape[-2], device=source.device).to(source.dtype)
    mask = (t < prefix[..., None])[..., None]
    budget = (source * mask).sum(-2, keepdim=True)
    # Fill the first integer slots fully, then place the fractional remainder.
    greedy = budget.sign() * (budget.abs() - t[:, None]).clamp(0.0, 1.0)
    return torch.where(mask, torch.lerp(source, greedy, fraction), source)
