"""Detect low evidence for end-effector translation using only two images.

This is an optional decision to hold, kept separate from the raw path model.
The training target is peak demonstrated displacement, computed from actions.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .neural import Block, conv


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cuts",
            torch.tensor([0.001, 0.005, 0.02, 0.05, 0.10, 0.20, 0.35, 0.55], dtype=torch.float),
        )
        self.net = nn.Sequential(
            conv(9, 32, 5, 2),
            conv(32, 48, 3, 2),
            Block(48),
            conv(48, 64, 3, 2),
            Block(64),
            conv(64, 96, 3, 2),
            Block(96),
        )
        self.head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 8))

    def forward(self, images, augment=False):
        x = images.float() / 255.0
        if augment:
            b = x.shape[0]

            def pick():
                return torch.rand(b, 1, 1, 1, 1, device=x.device)

            x = torch.where(pick() < 0.5, x, x.flip(3))
            x = torch.where(pick() < 0.2, x, x.flip(2))
            x = (x * (0.8 + 0.4 * pick()) + 0.14 * (pick() - 0.5)).clamp(0, 1)
        c, g = x.unbind(1)
        delta = (c - g).abs()
        inputs = torch.cat(
            [(c + g - 1.0) * 2.0, (delta * 4.0).clamp_max(3.0), (delta * 25.0).clamp_max(2.0)], -1
        )
        h = self.net(inputs.permute(0, 3, 1, 2)).float()
        v = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return self.head(v).float()

    def loss(self, images, target):
        logits = self(images, True)
        label = (target[:, None] > self.cuts).float()
        scores = F.binary_cross_entropy_with_logits(logits, label, reduction="none").mean(0)
        return scores.mean() + 0.4 * scores[1], scores.detach()


def load(path, device="cpu"):
    info = torch.load(path, weights_only=True, map_location="cpu")
    assert info["step"] == info["steps"] - 1
    net = Evidence()
    net.load_state_dict(info["model"])
    return net.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
