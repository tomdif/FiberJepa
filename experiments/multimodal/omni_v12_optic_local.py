"""Learn an actuator-to-motion map with a small correction from past observations.

Ablation and correction both predict each query independently of its order or
the other options. Every query in a recording shares the same calibration bank.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_control as core

D = 96
MODES = ["prior", "adapt"]


def scale(v):
    return F.normalize(v.float(), dim=-1, eps=1.0e-5)


def similarity(y, p):
    with torch.amp.autocast("cuda", enabled=False):
        return y.float() @ p.float().transpose(-1, -2)


def residual(f, r, k):
    # Fit an affine residual on the support examples only. Solve in the
    # four-dimensional sample space. No fitted weights cross recordings.
    with torch.amp.autocast("cuda", enabled=False):
        offset = f.float().mean(1, keepdim=True)
        x = f.float() - offset
        a = r.float().mean(1, keepdim=True)
        y = r.float() - a
        gram = similarity(x, x)
        ridge = 0.2 * gram.diagonal(dim1=1, dim2=2).mean(-1) + 0.05
        reg = gram + ridge[:, None, None] * torch.eye(4, device=f.device)
        weights = torch.linalg.solve_ex(reg, similarity(x, k.float() - offset)).result.transpose(-1, -2)
        weights = weights / weights.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return a + weights @ y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = core.mlp(7 * 7 * 8 + 16, D, 256)
        self.action = core.mlp(4 * 8 + 8, D, 256)

    def observe(self, x):
        assert x.shape[-3:] == (7, 7, 8)
        g = x.float().flatten(-3, -2)
        summary = torch.cat([g.mean(-2), g.square().mean(-2).sqrt()], -1)
        return scale(self.motion(torch.cat([g.flatten(-2), summary * 3.0], -1)))

    def forecast(self, past, u, options, mask, mode):
        n = len(mask)
        assert mode in MODES and u.shape == (n, 4, 4, 8) and mask.shape == (n, 8)
        assert options.shape[0] == n and options.shape[2:] == (4, 8)
        cmd = torch.cat([u, options], 1).float()
        f = torch.asinh(5 * cmd * mask[:, None, None]).flatten(-2)
        feat = torch.cat([f, mask[:, None].expand(n, cmd.shape[1], 8)], -1)
        direct = scale(self.action(feat))
        if mode == "prior":
            return direct[:, 4:]
        v = self.observe(past)
        adjust = residual(f[:, :4], v - direct[:, :4], f[:, 4:])
        return scale(direct[:, 4:] + 0.7 * adjust)


def loss(net, flow, actions, mask, mode):
    pred = net.forecast(flow[:, :4], actions[:, :4], actions[:, 4:], mask, mode)
    goal = net.observe(flow[:, 4:])
    scores = similarity(goal, pred)
    target = torch.arange(6, device=scores.device).expand(len(scores), -1)
    with torch.amp.autocast("cuda", enabled=False):
        match = F.cross_entropy(scores * 12.0, target)
        reverse = F.cross_entropy(scores.transpose(1, 2) * 12.0, target)
        align = 1.0 - scores.diagonal(dim1=1, dim2=2).mean()
        obj = match + reverse + 0.5 * align
        right = (scores.argmax(2) == target).float().mean()
        state = (scores.argmax(1) == target).float().mean()
        return obj, torch.stack([match, reverse, align, right, state]).detach()
