"""Infer corrections from the co-variation of actions and visual outcomes.

All paths use the same horizons and actor. The correction solves a
regularized least-squares problem in the span of predicted effects.
Local search and time scaling serve as proposal-matched controls.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_recourse as base

KINDS = ["secant", "permuted", "tempo", "local"]


def inverse(z, g, pred, commands):
    # Demand a predictor correction for the best path at each horizon.
    # Direction and extrapolation are paired. Damping scales with spread.
    n, h = pred.shape[:2]
    w = (z - g).float().square().mean(-1)
    w = (0.20 + 0.80 * w / w.mean().clamp_min(1.0e-5)).sqrt()
    err = ((pred.float() - g.float()) * w[:, :, None]).transpose(0, 1).flatten(2)
    choice = err.square().mean(-1).argmin(-1)
    center = err - err.mean(1, keepdim=True)
    anchor = err[torch.arange(h, device=z.device), choice]
    gram = center @ center.transpose(1, 2)
    ridge = gram.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1.0e-5) * 0.15
    rhs = center @ (-anchor[:, :, None])
    coeff = torch.linalg.solve_ex(gram + ridge[:, None, None] * torch.eye(n, device=z.device), rhs).result[
        ..., 0
    ]
    coeff = coeff - coeff.mean(-1, keepdim=True)
    coeff = coeff / coeff.norm(dim=-1, keepdim=True).clamp_min(1.0)
    u = commands.float().flatten(1)
    steps = u[choice]

    def proposal(v):
        delta = coeff @ v
        return torch.cat((steps + delta, steps + 2 * delta)).clamp(-1, 1).view(2 * h, *commands.shape[1:])

    return proposal(u), proposal(u.roll(n // 2, 0)), coeff, choice


def timing(commands):
    # For the leading path, change playback rate and amplitude independently.
    u = commands[0].flatten(0, 1)
    t = torch.arange(16, device=u.device)
    idx = (torch.tensor([0.5, 0.75, 1.5, 2.0], device=u.device)[:, None] * t).long().clamp(max=15)
    a = u[idx]
    return torch.cat((a, 1.75 * a)).clamp(-1.0, 1.0).reshape(8, 4, 4, 8)


def local(commands, cost):
    top = commands[cost.argsort()[:8]]
    mean = top.mean(0)
    return torch.cat((0.5 * (top[:4] + mean), 2 * top[:4] - mean)).clamp(-1.0, 1.0)


def expand(z, g, pred, commands, cost):
    assert commands.shape == (32, 4, 4, 8)
    with torch.amp.autocast("cuda", enabled=False):
        a, b, v, k = inverse(z, g, pred, commands)
        return dict(secant=a, permuted=b, tempo=timing(commands), local=local(commands, cost)), v, k


def evaluate(net, z, g, vel, mask, bank):
    n = len(bank)
    repeat = lambda x: x.expand(n, *x.shape[1:])
    masks = repeat(mask)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        a, b = net.world.step_twin(repeat(z), repeat(vel), bank[:, 0], masks)
        p = F.layer_norm((a + b) * 0.5, (z.shape[-1],))
        pred, ta, tb = net.world.rollout_twin(p, p - z, bank[:, 1:], masks)
        sequence = torch.cat([p[:, None], pred], 1).float()
        unc = ((a - b).float().square().mean((1, 2)) + (ta - tb).float().square().mean((1, 2, 3)) * 3) / 4
        return base.score(z, g, sequence, unc, bank), sequence, unc
