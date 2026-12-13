"""Move endpoint error into the range of a local, constrained action map.

These derivatives are taken through the learned contact predictor only.
There is no differentiation through physical rollouts or access to a simulator.
"""

from __future__ import annotations

import torch

from fiber.pro.model import local
from fiber.pro.search import pick


def coordinates(path, goal):
    delta = path[..., 2:4] - goal[:, None, None, 2:4]
    phase = local(path[..., 4:6], goal[:, None, None, 4:6])
    angle = torch.atan2(phase[..., 1:], phase[..., :1])
    return torch.cat((delta / 8.55, angle / 0.342), -1)


def linearize(search, x, g, actions, scale):
    """One predictive rollout per candidate and three reverse derivatives."""
    with torch.enable_grad():
        a = actions.detach().requires_grad_(True)
        score = search.cost(x, g, a, scale)
        b, n, h = actions.shape[:3]
        states = search.predicted.view(b, n, h, -1)
        controls = score.detach().topk(search.keep, 1, largest=False).indices
        paths = pick(states, controls)
        residual = coordinates(paths, g)
        mag = residual.detach().square().sum(-1)
        time = search.times
        late = (time - search.left.clamp_min(1)).clamp_min(0.0)
        target = (mag.sqrt() + time * 0.04 + late * 3.0).argmin(-1)
        r = residual.gather(2, target[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        grads = []
        for i in range(3):
            grad = torch.autograd.grad(r[..., i].sum(), a, retain_graph=i < 2)[0]
            grads.append(pick(grad, controls).flatten(-2))
        J = torch.stack(grads, 2)
    return (
        pick(actions, controls),
        paths.detach(),
        r.detach(),
        torch.nan_to_num(J).clamp(-60.0, 60.0),
    )


def solve(a, b):
    """Three-dimensional positive definite solve, supporting CUDA graphs."""
    L = a[..., 0, 0].clamp_min(1e-7).sqrt()
    m = a[..., 1, 0] / L
    n = a[..., 2, 0] / L
    O = (a[..., 1, 1] - m.square()).clamp_min(1e-7).sqrt()
    p = (a[..., 2, 1] - m * n) / O
    q = (a[..., 2, 2] - n.square() - p.square()).clamp_min(1e-7).sqrt()
    x, y, z = b.unbind(-1)
    v = x / L
    w = (y - m * v) / O
    z = (z - n * v - p * w) / (q * q)
    y = (w - p * z) / O
    x = (v - m * y - n * z) / L
    return torch.stack((x, y, z), -1)


def adjust(search, parents, plans, r, J, count, improve=True):
    """A local regularized projection into the predicted goal set.

    A second iteration can route remaining error through controls that
    did not hit their bounds. All children must still be re-scored.
    """
    B, K, H, _ = parents.shape
    P = count // K
    assert plans.shape[1] >= count + K and count == P * K
    base = parents.flatten(-2)[:, None]
    local = plans[:, K : K + count].reshape(B, P, K, 2 * H)
    i = torch.arange(P, device=local.device)[None, :, None, None]
    noise = torch.where(i < 4, 0.0, torch.where(i < 8, 0.25, 1.0))
    u = base + (local - base) * noise
    reg = torch.where(i % 3 == 0, 0.45, torch.where(i % 3 == 1, 1.6, 5.0))
    scale = torch.where(i % 4 < 2, 0.50, 1.0)
    bound = torch.where(i % 3 == 0, 0.16, torch.where(i % 3 == 1, 0.44, 0.9))
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    for step in range(2 if improve else 1):
        error = (J[:, None] * (u - base)[..., None, :]).sum(-1) + r[:, None]
        uphill = (error[..., None] * J[:, None]).sum(-2)
        outward = (u * uphill < 0) & (u.abs() > 0.995)
        active = torch.where(outward, 0.0, 1.0)
        grad = J[:, None] * active[..., None, :]
        ker = (grad[..., None, :] * grad[..., None, :, :]).sum(-1)
        delta = solve(ker + reg[..., None] * eye, error)
        change = -(grad * delta[..., None]).sum(-2)
        norm = change.abs().amax(-1, keepdim=True).clamp_min(1.0e-6)
        u = (u + change * (scale * torch.minimum(bound / norm, torch.ones_like(norm)))).clamp(
            -1.0, 1.0
        )
    new = u.reshape(B, count, H, 2)
    return torch.cat((plans[:, :K], new, plans[:, K + count :]), 1)
