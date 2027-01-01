"""Advect a normalized distribution of visible change across image patches.

Input to both variants is one image and optionally an earlier image. Predict
how much signal leaves each source patch and where that signal lands in
a 5 by 5 neighborhood. Both variants see the edge and change features. Only
one has a direct prior on outgoing mass. The target is a distribution over
observed effects, never a reconstructed frame.
"""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ["uniform", "carry"]


def normalized(v):
    assert v.shape[-1] == 256
    total = v.sum(-1, keepdim=True)
    return torch.where(total > 0, v / total.clamp_min(1.0e-12), torch.full_like(v, 1.0 / 256))


def tiles(x):
    n = x.shape[0]
    return x.reshape(n, 16, 7, 16, 7, 3).sum((2, 4, 5)).flatten(1)


def observed(x, y):
    return normalized(tiles((x.float() - y.float()).square()))


def priors(x, past, has):
    assert x.dtype == past.dtype == torch.uint8 and x.shape == past.shape and x.shape[1:] == (112, 112, 3)
    assert has.shape == (len(x), 1)
    y = x.float()
    gx = y.diff(dim=1, append=y[:, -1:])
    gy = y.diff(dim=2, append=y[:, :, -1:])
    edge = normalized(tiles(gx.square() + gy.square()))
    change = observed(x, past)
    known = has.float()
    history = change * known + (1.0 - known) * edge
    return edge, history, 0.75 * history + 0.25 * edge


def route(source, logits, available):
    assert logits.shape[1:] == (25, 256)
    kernel = logits.masked_fill(~available, -torch.inf).softmax(1)
    return F.fold(kernel * source[:, None], (16, 16), 5, padding=2).flatten(1)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.core = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.core(x) + x


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.view = nn.Conv2d(6, 48, 7, stride=7)
        self.core = nn.Sequential(
            nn.Conv2d(51, 64, 1),
            Residual(64),
            Residual(64),
            Residual(64),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 26, 1),
        )
        self.register_buffer("available", F.unfold(torch.ones(1, 1, 16, 16), 5, padding=2).bool())

    def forward(self, x, past, has):
        n = len(x)
        edge, history, prior = priors(x, past, has)
        known = has.float().reshape(n, 1, 1, 1)
        scaled = (x.float() - 127.5) / 127.5
        delta = (x.float() - past.float()) * (known / 127.5)
        rgb = self.view(torch.cat((scaled, delta), -1).permute(0, 3, 1, 2))
        side = torch.stack([(256 * edge + 0.05).log(), (256 * history + 0.05).log(), has.expand(-1, 256)], 1)
        read = self.core(torch.cat([rgb, side.reshape(n, 3, 16, 16).to(rgb.dtype)], 1)).float().flatten(2)
        outgoing = read[:, 0]
        if self.mode == "carry":
            outgoing = outgoing + (0.95 * prior + 0.05 / 256).log()
        moved = route(outgoing.softmax(-1), read[:, 1:], self.available)
        return moved


def smooth(q):
    return 0.95 * q + 0.05 / 256


def loss(q, y):
    return -(smooth(q).log() * y).sum(1).mean()
