"""A goal-only attention map trained on order within replay clips.

A patch of the desired observation is useful if emphasizing it lets a
weighted image distance rank nearby versus earlier observations of the
same trajectory. Predictions see the target only. The two outcomes under
comparison and their ordering are withheld until loss computation.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Ordinal(nn.Module):
    def __init__(self, d=256, width=64):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.SiLU())
        self.merge = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1, bias=False))

    def forward(self, goal):
        if goal.ndim != 3 or goal.shape[-2] != 256:
            raise ValueError("expected a batch of goal embeddings on a 16 by 16 grid")
        z = self.local(goal)
        context = z.mean(1, keepdim=True).expand_as(z)
        raw = self.merge(torch.cat((z, context), -1)).float().squeeze(-1)
        # Restrict dynamic range and keep every patch in the objective.
        score = 2 * torch.tanh(raw)
        return F.softmax(score, dim=-1) * score.size(-1)


def gap(weight, early, late):
    if early.shape != late.shape or early.shape != weight.shape:
        raise ValueError("one cost per goal patch")
    a = (weight * early).mean(-1)
    b = (weight * late).mean(-1)
    return (a - b) / (a + b + 0.0001)


def loss(weight, early, late):
    delta = gap(weight, early, late)
    return F.softplus(-4 * delta).mean() + 0.015 * weight.log().square().mean()


def combine(observation, goal, map_):
    d = (observation.float() - goal.float()).square().mean(-1)
    if map_.shape != d.shape:
        raise ValueError("goal and relevance map must correspond")
    base = 0.20 + 0.80 * d / d.mean(-1, keepdim=True).clamp_min(1.0e-5)
    fixed = base * map_
    return fixed * (base.sum(-1, keepdim=True) / fixed.sum(-1, keepdim=True).clamp_min(1.0e-5))
