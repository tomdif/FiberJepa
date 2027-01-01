"""Represent both commands and image motion by their relations to the same earlier blocks.

Each observation is encoded independently of candidate actions. The action
predictor has no access to query motion, query position or other proposals.
The four anchors are aligned by time across modalities, never by a task ID.
"""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ["coordinates", "relational", "joint"]
SLOTS = 4
D = 32


def products(x):
    # Offline inputs are half-precision observations and single-precision controls.
    # Double accumulation keeps permutations of axes numerically stable.
    z = x.double()
    k = (z @ z.transpose(-1, -2)).float()
    inv = torch.rsqrt(k.diagonal(dim1=-1, dim2=-2) + 1.0e-5)
    corr = k * inv[..., None] * inv[..., None, :]
    return torch.cat((torch.asinh(5 * k), corr), -1).flatten(-2)


def pair(q, s):
    assert q.shape[0] == len(s) and s.shape[1] == SLOTS and q.shape[2:] == s.shape[2:]
    return torch.cat(
        (q[:, :, None].expand(-1, -1, SLOTS, -1, -1), s[:, None].expand(-1, q.shape[1], -1, -1, -1)), dim=3
    )


def field(f):
    assert f.shape[-3:] == (7, 7, 8)
    x = f.float().flatten(-3, -2)
    # Three vector fields are local motion, magnitude-weighted motion,
    # and absolute motion. Preserve scalar summaries as a separate channel.
    v = torch.cat((x[..., :4], x[..., 6:]), -1).reshape(*x.shape[:2], 49, 3, 2).transpose(2, 3)
    scalar = x[..., 4:6].transpose(-1, -2)
    avg = v.double().mean(-2).float()
    return v.flatten(-2), avg, scalar


class Slots(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(n, 160), nn.SiLU(), nn.Linear(160, 96), nn.LayerNorm(96))
        self.head = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, D))

    def forward(self, x):
        h = self.pair(x)
        global_context = h.mean(2, keepdim=True).expand_as(h)
        return F.normalize(self.head(torch.cat((h, global_context), -1)).flatten(-2), dim=-1, eps=1.0e-5)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(392, 128), nn.SiLU(), nn.Linear(128, 64))
        self.motion = Slots(128 + 72 + 72 + 32)
        self.control = Slots(64 + 128 + 8)

    def observe(self, support, q, mode):
        assert mode in MODES

        def raw(x):
            return self.project(x.flatten(-3).float()).unsqueeze(-2)

        x = pair(raw(q), raw(support)).flatten(-2)
        a, b = field(q), field(support)
        geo = torch.cat([products(pair(v, w)) for v, w in zip(a, b, strict=True)], -1)
        return self.motion(torch.cat((x * int(mode != "relational"), geo * int(mode != "coordinates")), -1))

    def forecast(self, support, q, mask, mode):
        assert mode in MODES
        assert support.shape[1:] == (4, 4, 8) and q.shape[2:] == (4, 8)
        m = mask.float()[:, None, None]
        p = pair(q.float() * m, support.float() * m)
        x = torch.asinh(5 * p.flatten(-2))
        geo = products(p)
        axes = m.expand(-1, q.shape[1], SLOTS, -1)
        return self.control(
            torch.cat((x * int(mode != "relational"), geo * int(mode != "coordinates"), axes), -1)
        )


def loss(net, flow, u, mask, mode):
    y = net.observe(flow[:, :4], flow[:, 4:], mode)
    p = net.forecast(u[:, :4], u[:, 4:], mask, mode)
    scores = y @ p.transpose(1, 2)
    t = torch.arange(6, device=u.device).expand(len(u), -1)
    match = 0.5 * (F.cross_entropy(12 * scores, t) + F.cross_entropy(12 * scores.transpose(1, 2), t))
    objective = match + 0.5 * (1 - scores.diagonal(dim1=1, dim2=2).mean())
    correct = torch.stack([(scores.argmax(-1) == t).float().mean(), (scores.argmax(-2) == t).float().mean()])
    return objective, correct.detach()
