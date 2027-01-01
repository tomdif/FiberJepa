"""Condition visible motion on a new field of view without naming the camera.

The current image is shared across every query and comes before candidate
commands. Its RGB grid can modulate motion features. No later context.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_missing_view as base

MODES = ["neutral", "scene"]


class Missing(base.Missing):
    def __init__(self):
        super().__init__()
        self.style = nn.Sequential(nn.Linear(147, 96), nn.SiLU(), nn.Linear(96, 256, bias=False))

    def forward(self, x, history, mask, current, mode):
        assert current.shape == (len(x), 7, 7, 3)
        assert mode in MODES and x.shape[2:] == (7, 7, 8)
        b, q = x.shape[:2]
        assert history.shape == (b, 4, 4, 8) and mask.shape == (b, 8)
        g = x.float().flatten(-3, -2)
        summary = torch.cat((g.mean(-2), g.square().mean(-2).sqrt()), -1)
        z = self.frame(torch.cat((g.flatten(-2), 3 * summary), -1))
        context = current.float() / (256 * 127.5) - 1
        context = context - context.mean((1, 2), keepdim=True)
        if mode == "neutral":
            context = torch.zeros_like(context)
        gain, bias = self.style(context.flatten(1)).tanh().chunk(2, dim=-1)
        z = z * (1 + gain[:, None]) + bias[:, None]
        u = torch.asinh(5 * history.float() * mask[:, None, None]).flatten(-2)

        items = torch.cat(
            (
                z[:, :, None].expand(-1, -1, 4, -1),
                u[:, None].expand(-1, q, -1, -1),
                mask[:, None, None].expand(-1, q, 4, -1),
            ),
            dim=-1,
        )
        h = self.head(items)
        mean = h.mean(2, keepdim=True).expand_as(h)
        return F.normalize(self.read(torch.cat([h, mean], -1)).flatten(-2), dim=-1, eps=1e-5)


def loss(net, predictor, x, actions, mask, current, mode):
    with torch.no_grad():
        goal = predictor.observe(x[:, :4], x[:, 4:], "joint")
        pred = predictor.forecast(actions[:, :4], actions[:, 4:], mask, "joint")
    z = net(x[:, 4:], actions[:, :4], mask, current, mode)
    values = z @ pred.transpose(1, 2)
    target = torch.arange(6, device=x.device).expand(len(x), -1)
    fit = 0.5 * (F.cross_entropy(values * 12, target) + F.cross_entropy(values.transpose(1, 2) * 12, target))
    alignment = 1 - (goal * z).sum(-1).mean()
    return fit + 0.5 * alignment, torch.stack(
        [(values.argmax(-1) == target).float().mean(), (values.argmax(-2) == target).float().mean()]
    ).detach()
