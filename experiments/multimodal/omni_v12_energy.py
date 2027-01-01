"""Forecast multiple possible next command blocks from a frozen shared JEPA.

Only the auxiliary output heads train. Each atom is an entire four-command
path. Scoring uses RMS distance on available axes without simulator input.
"""

import torch
from torch import nn

from . import omni_v12_chord_net as core

N = 8
D = core.D
MODES = ["distance", "energy"]


def features(net, before, now, goal, previous, mask, visible):
    ctx, _, _ = net.local(before, now, previous, mask, visible)
    est = net.estimate(previous, mask, visible)
    anchor, path = net.steer(ctx, now, goal, mask, est, "chord")
    width = (4.0 * est[1]).clamp(0.08, 2.0)
    cond = torch.cat([ctx, goal, goal - now, 6 * path.flatten(1), anchor.flatten(1), width.flatten(1)], 1)
    return cond, anchor, width, mask


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = core.core.mlp(4 * D + 32 + 8 + 1 + 3 * 32, N * 32, 384)
        with torch.no_grad():
            self.head[-1].weight.mul_(0.18)
            self.head[-1].bias.zero_()

    def forward(self, x, anchor, width, mask):
        delta = self.head(x).float().reshape(len(x), N, 4, 8).tanh()
        return (anchor[:, None] + delta * width[:, None]).clamp(-1, 1) * mask[:, None, None]


def pairwise(u, mask):
    assert u.shape == (len(u), N, 4, 8)
    x = (u.float() * mask[:, None, None]).flatten(2)
    scale = (mask.sum(1) * 4.0).clamp_min(1.0).sqrt()
    return torch.linalg.vector_norm(x[:, :, None] - x[:, None], dim=-1) / scale[:, None, None]


def parts(u, target, mask):
    assert target.shape == (len(u), 4, 8)
    err = ((u.float() - target.float()[:, None]) * mask[:, None, None]).flatten(2)
    scale = (mask.sum(1) * 4.0).clamp_min(1.0).sqrt()
    fit = torch.linalg.vector_norm(err, dim=2).mean(1) / scale
    spread = 0.5 * pairwise(u, mask).mean((1, 2))
    return fit, spread


def representatives(u, mask):
    # A single kernel width per observation, half the median distance
    # between distinct candidate indices.
    d = pairwise(u, mask)
    j, k = torch.triu_indices(N, N, offset=1, device=u.device)
    width = d[:, j, k].median(1).values.clamp_min(0.0001) * 0.5
    density = torch.exp(-0.5 * (d / width[:, None, None]).square()).sum(2)
    batch = torch.arange(len(u), device=u.device)
    return {"mean": u.mean(1), "central": u[batch, d.mean(2).argmin(1)], "dense": u[batch, density.argmax(1)]}
