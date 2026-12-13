"""Measure how a candidate's visual distance changes along a direction of action.

This is an offline training prior. Only the middle of the reference trajectory
is observed. There are no ground truth pictures for perturbed commands.
"""

from __future__ import annotations

import torch

EDGES = (0, 5, 10, 20, 30, 50, 70, 100, 125, 150, 200, 300, 450)


def response_curve(z, p):
    """Robust visual variation per displacement from training frames only.

    Movement can coincide with object motion, so this is an association, not
    a decomposition of the cause of each change in the visual features.
    """
    shift = (p[:, 1:, :2] - p[:, :1, :2]).norm(dim=-1)
    change = (z[:, 1:] - z[:, :1]).square().mean(-1)
    knots = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        mask = (shift >= lo) & (shift < hi)
        n = int(mask.sum())
        if n < 4:
            raise ValueError("Insufficient training variation")
        knots.append([n, float(shift[mask].median()), float(change[mask].median())])
    return knots


def margin(d, curve):
    """Monotone linear interpolation of median feature MSE. Constant outside support."""
    xy = d.new_tensor([[0.0, 0.0], *[q[1:] for q in curve]])
    x = xy[:, 0].contiguous()
    y = xy[:, 1].cummax(0).values
    i = torch.searchsorted(x[1:].contiguous(), d.contiguous()).clamp_max(len(x) - 2)
    t = ((d - x[i]) / (x[i + 1] - x[i])).clamp(0.0, 1.0)
    return torch.lerp(y[i], y[i + 1], t)


def perturb(u, seed):
    """One disturbance per trajectory. No goal, object state or episode grade."""
    g = torch.Generator(device=u.device).manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=g, device=u.device, dtype=u.dtype)

    n, k = u.shape[:2]
    # Interleave errors in scale, heading and changes of direction.
    style = torch.arange(n, device=u.device)[:, None, None, None] % 3
    drift = normal(n, 1, 1, 2) * (0.16 / k**0.5)
    bends = normal(n, k, 1, 2) * 0.22
    end = torch.where(style == 0, torch.zeros_like(u), u + torch.where(style == 1, drift, bends))
    mid = torch.lerp(u, end, 0.5)
    return torch.stack([u, mid, end], 1)


def penalties(error, cost):
    """Prefer visual predictions closer to the true future on the demonstrated path.

    Compare the two adjacent steps and the whole segment. Penalize only
    shortfalls. Cost is fixed before training any correction.
    """
    if error.shape != cost.shape or error.shape[-1] != 3:
        raise ValueError("Expected three evaluations of the same example")
    residual = error - cost
    delta = residual[..., 1:] - residual[..., :-1]
    long = residual[..., 2] - residual[..., 0]
    return 0.5 * ((-delta).relu().sum(-1) + (-long).relu())
