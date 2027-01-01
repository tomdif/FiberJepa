"""Use displacement between patch embeddings to predict a command innovation.

Subtract each patch's soft correspondence to its own frame to remove
apparent motion caused by ambiguous matches. Measure it both ways across
the current and requested images, and from recent history to the current
image. The comparison policy receives exactly the same controls and motion
magnitudes but no spatial field. No domain or camera input.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_clock_policy as prior

FEATURES = 2 * 6 * 16
K = prior.K + 2
WIDTH = prior.WIDTH + 32 + FEATURES


def field(a, b):
    assert a.ndim == 3 and a.shape == b.shape and a.size(1) == 256
    a = a.float()
    b = b.float()
    xy = torch.arange(16, dtype=torch.float, device=a.device)
    positions = torch.stack(torch.meshgrid(xy, xy, indexing="ij"), -1).reshape(256, 2)

    def normalized(x):
        return F.normalize(x - x.mean(1, keepdim=True), dim=-1, eps=1.0e-5)

    x = normalized(a)
    y = normalized(b)

    def cor(m, n):
        return (16.0 * (m @ n.transpose(1, 2))).softmax(-1) @ positions

    fwd = cor(x, y) - cor(x, x)
    bwd = cor(y, x) - cor(y, y)
    energy = (b - a).square().mean(-1, keepdim=True)
    scale = (energy / (energy.mean(1, keepdim=True) + 0.02)).clamp_max(8.0)
    packed = torch.cat([fwd * scale, bwd * scale, energy * 10.0, scale], -1)
    return packed.reshape(len(a), 4, 4, 4, 4, 6).mean((2, 4)).asinh().flatten(1)


def describe(previous, current, goal):
    return torch.cat([field(previous, current), field(current, goal)], 1)


def assemble(summary, bank, spatial, kind):
    assert kind in ("memory", "transport")
    assert bank.shape == (len(summary), 20, 4, 8)
    last = -bank[:, 18].flip(1)
    hold = last[:, 3:].expand_as(last)
    options = torch.cat([bank, last[:, None], hold[:, None]], 1)
    if kind == "memory":
        spatial = torch.zeros_like(spatial)
    features = torch.cat([summary, last.flatten(1), spatial], 1)
    return features, options


class Innovation(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, K + 32),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, actions, mask):
        out = self.net(x.float())
        w = out[:, :K].softmax(-1)
        mix = (w[:, :, None, None] * actions).sum(1)
        # A bounded residual can point outside the span of old actions,
        # including on the first frame of an episode.
        correction = 0.35 * out[:, K:].reshape(-1, 4, 8).tanh()
        y = (mix + correction).clamp(-1, 1) * mask[:, None]
        return y, w, correction


def loss(y, label):
    return ((y - label).square().sum(-1).mean(-1) / (0.10 + label.square().sum(-1).mean(-1))).mean()
