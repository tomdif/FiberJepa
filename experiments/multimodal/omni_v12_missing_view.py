"""When context changes abruptly, forget the old optical measurements but retain commands.

The normal predictor and encoder are immutable. The learned missing-input
representation is shared across all sources and operates per query.
"""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ["forget", "retain"]


def change(previous, current):
    """Inputs are 16x16 cell RGB sums, up to block 3 and a single block 4 frame."""
    assert previous.shape == (len(current), 4, 7, 7, 3) and current.shape[1:] == (7, 7, 3)
    rgb = torch.cat((previous.float(), current[:, None].float()), 1) / 256
    distance = rgb.diff(dim=1).abs().mean(-1).flatten(2).median(-1).values
    return (distance[:, 3] > 12) & (distance[:, 3] > 4 * distance[:, :3].amax(1))


class Missing(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(408, 192), nn.SiLU(), nn.Linear(192, 128), nn.LayerNorm(128))
        self.head = nn.Sequential(nn.Linear(168, 160), nn.SiLU(), nn.Linear(160, 96), nn.LayerNorm(96))
        self.read = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 32))

    def forward(self, x, history, mask, mode):
        assert mode in MODES and x.shape[2:] == (7, 7, 8)
        b, q = x.shape[:2]
        assert history.shape == (b, 4, 4, 8) and mask.shape == (b, 8)
        g = x.float().flatten(-3, -2)
        summary = torch.cat((g.mean(-2), g.square().mean(-2).sqrt()), -1)
        z = self.frame(torch.cat((g.flatten(-2), 3 * summary), -1))
        u = torch.asinh(5 * history.float() * mask[:, None, None]).flatten(-2)
        if mode == "forget":
            u = torch.zeros_like(u)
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


def encode(net, missing, past, obs, commands, mask, flag, mode):
    base = net.observe(past, obs, "joint")
    assert flag.shape == (len(base),) and flag.dtype == torch.bool
    if not flag.any():
        return base
    replacement = missing(obs, commands, mask, mode)
    return torch.where(flag[:, None, None], replacement, base)


def loss(net, predictor, x, actions, mask, mode):
    with torch.no_grad():
        goal = predictor.observe(x[:, :4], x[:, 4:], "joint")
        pred = predictor.forecast(actions[:, :4], actions[:, 4:], mask, "joint")
    z = net(x[:, 4:], actions[:, :4], mask, mode)
    values = z @ pred.transpose(1, 2)
    target = torch.arange(6, device=x.device).expand(len(x), -1)
    fit = 0.5 * (F.cross_entropy(values * 12, target) + F.cross_entropy(values.transpose(1, 2) * 12, target))
    alignment = 1 - (goal * z).sum(-1).mean()
    return fit + 0.5 * alignment, torch.stack(
        [(values.argmax(-1) == target).float().mean(), (values.argmax(-2) == target).float().mean()]
    ).detach()
