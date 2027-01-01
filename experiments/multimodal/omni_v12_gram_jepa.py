"""Predict visible motion using a control coordinate system supplied by four past effects.

Dot products between sequences do not depend on an orthogonal change in
control coordinates. All modes use one shared predictor across sources.
"""

import torch
from torch import nn

from . import omni_v12_optic_local as raw

D = raw.D
MODES = ["coordinates", "products", "joint"]


def pairs(u, q, mask, mode):
    assert mode in MODES
    b, n = q.shape[:2]
    assert u.shape == (b, 4, 4, 8) and q.shape == (b, n, 4, 8) and mask.shape == (b, 8)
    with torch.autocast(device_type=u.device.type, enabled=False):
        past = u.float() * mask[:, None, None, :]
        option = q.float() * mask[:, None, None, :]
        left = option[:, :, None].expand(-1, -1, 4, -1, -1)
        right = past[:, None].expand(-1, n, -1, -1, -1)
        coordinates = torch.asinh(5.0 * torch.cat((left.flatten(-2), right.flatten(-2)), -1))
        products = torch.cat(
            [
                (a @ b0.transpose(-1, -2)).flatten(-2)
                for a, b0 in [(left, left), (right, right), (left, right)]
            ],
            -1,
        )
        products = torch.asinh(5.0 * products)
        if mode == "coordinates":
            products = torch.zeros_like(products)
        if mode == "products":
            coordinates = torch.zeros_like(coordinates)
        return torch.cat((coordinates, products, mask[:, None, None].float().expand(-1, n, 4, -1)), -1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = raw.core.mlp(7 * 7 * 8 + 16, D, 256)
        self.compare = nn.Sequential(nn.Linear(120, 160), nn.SiLU(), nn.Linear(160, 2 * D + 1))
        self.response = nn.Sequential(
            nn.LayerNorm(2 * D), nn.Linear(2 * D, 192), nn.SiLU(), nn.Linear(192, D)
        )

    def observe(self, x):
        return raw.Model.observe(self, x)

    def forecast(self, past, u, q, mask, mode):
        # Each earlier transition is a key. Queries cannot interact.
        vx = self.observe(past)
        x = pairs(u, q, mask, mode)
        a, v, logits = self.compare(x).float().split([D, D, 1], -1)
        weights = logits.softmax(2)
        past_value = vx.float()[:, None]
        signal = (weights * torch.cat((a, v * past_value * D**0.5), -1)).sum(2)
        estimate = self.response(signal).float() + (weights * past_value).sum(2)
        return raw.scale(estimate)


def loss(net, flow, u, mask, mode):
    y = net.observe(flow[:, 4:])
    p = net.forecast(flow[:, :4], u[:, :4], u[:, 4:], mask, mode)
    scores = raw.similarity(y, p)
    indices = torch.arange(6, device=scores.device).expand(len(u), 6)
    match = 0.5 * (
        nn.functional.cross_entropy(scores * 12.0, indices)
        + nn.functional.cross_entropy(scores.transpose(1, 2) * 12.0, indices)
    )
    l = match + 0.5 * (1.0 - scores.diagonal(dim1=1, dim2=2).mean())
    return l, torch.stack(
        [(scores.argmax(-1) == indices).float().mean(), (scores.argmax(-2) == indices).float().mean()]
    ).detach()
