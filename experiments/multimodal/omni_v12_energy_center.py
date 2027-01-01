"""Predict uncertainty around exactly the original deterministic command.

All eight proposed paths are projected together. For each command component,
the nearest bounded set with the specified mean is a common shift followed
by clipping. The original command remains a separate, unmodified output.
"""

import torch


def project(paths, center):
    assert paths.ndim == 4 and paths.shape[1:3] == (8, 4)
    assert center.shape == paths[:, 0].shape
    assert paths.is_floating_point() and center.is_floating_point()
    assert paths.device == center.device
    dtype = torch.float64 if paths.dtype == torch.float64 else torch.float32
    x = paths.to(dtype)
    target = center.to(dtype)[:, None]
    lo = torch.full_like(target, -2.0)
    hi = torch.full_like(target, 2.0)
    for _ in range(48 if dtype == torch.float64 else 28):
        offset = (lo + hi) * 0.5
        below = (x + offset).clamp(-1.0, 1.0).mean(1, keepdim=True) < target
        lo = torch.where(below, offset, lo)
        hi = torch.where(below, hi, offset)
    adjusted = (x + (lo + hi) * 0.5).clamp(-1.0, 1.0)
    # At the boundary only a repeated point is feasible. Preserve exactly
    # constant channels (including inactive controls) without a roundoff.
    constant = (x == x[:, :1]).all(1, keepdim=True)
    return torch.where((target.abs() == 1.0) | constant, target, adjusted)


@torch.no_grad()
def forecast(command, paths):
    return command, project(paths, command)
