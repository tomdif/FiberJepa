"""Visual proprioception learned from synchronized, offline robot video."""

import torch
from torch import nn
from torch.nn import functional as F

from ..neural import Block, conv
from .vision import CP, FOCAL, SP


class ArmSight(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.cfg = dict(width=width)
        self.enc = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(12, 48, 3, 2),
            Block(48),
            conv(48, 64, 3, 2),
            Block(64),
            conv(64, width),
            Block(width),
        )
        yy, xx = torch.meshgrid(torch.arange(28), torch.arange(28), indexing="ij")
        self.register_buffer("xy", torch.stack((xx, yy), 0)[None].float() * 8 + 3.5)
        self.neck = nn.Sequential(conv(width + 2, width), Block(width), Block(width))
        self.local = nn.Conv2d(width, 64, 1)
        self.global_head = nn.Sequential(
            conv(width, width, 3, 2),
            Block(width),
            conv(width, 40, 3, 2),
            nn.Flatten(),
            nn.Linear(40 * 7 * 7, 192),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(192 + 61 + 2, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 20),
        )
        self.register_buffer("mean", torch.zeros(19))
        self.register_buffer("sd", torch.ones(19))

    def forward(self, im):
        b = len(im)
        x = (im.permute(0, 3, 1, 2).float() - 68.0) / 60.0
        h = self.enc(x)
        grid = (self.xy - 111.5) / 80.0
        h = self.neck(torch.cat([h, grid.expand(b, -1, -1, -1)], 1))
        m = self.local(h).float()
        logits = m[:, 0].flatten(1)
        prob = logits.softmax(-1).view(b, 1, 28, 28)
        uv = ((self.xy + 8.0 * m[:, 1:3]) * prob).sum((2, 3))
        pooled = (m[:, 3:] * prob).sum((2, 3))
        context = self.global_head(h)
        f = self.out(torch.cat([(uv - 111.5) / 80.0, context, pooled], -1)).float()
        # First output is the arm base depth parameter (scaled x).
        sx = f[:, 12]
        xx = 1.287 - 0.425 - 0.1 * sx
        u, v = ((uv - 111.5) / FOCAL).unbind(1)
        zz = xx * (SP + v * CP) / (CP - v * SP)
        xyz = torch.stack([sx, 10 * u * (CP * xx + SP * zz), 10 * (0.509 - zz)], 1)
        pred = f[:, :19] * self.sd + self.mean
        yaw = f[:, 15:17]
        closure = f[:, 17:18] * 1.5 + 1.0
        contact = torch.sigmoid(f[:, 18:19])
        theta = torch.atan2(yaw[:, 1:2], yaw[:, 0:1]) * 0.5
        unit = torch.cat([theta.cos(), theta.sin()], 1)
        state = torch.cat([pred[:, :12], xyz, unit, closure, contact], 1)
        return state, uv, yaw, logits, f[:, 18]

    def loss(self, im, arm, uv):
        state, q, yaw, logits, grip = self(im)

        def l1(err, b):
            return F.smooth_l1_loss(err, torch.zeros_like(err), beta=b)

        px = l1(q - uv, 0.5)
        raw = ((uv[:, :, None, None] - self.xy) / 6.0).square().sum(1)
        heat = F.cross_entropy(logits, (-0.5 * raw.flatten(1)).softmax(1))
        cp = l1(state[:, 12:15] - arm[:, 12:15], 0.022)
        c, s = arm[:, 15], arm[:, 16]
        angle = l1(yaw - torch.stack([c * c - s * s, 2 * c * s], 1), 0.15)
        pos = l1(((state - arm) / self.sd)[:, :5], 0.08)
        vel = l1(((state - arm) / self.sd)[:, 6:12], 0.4)
        opened = l1(state[:, 17] - arm[:, 17], 0.08)
        contact = F.binary_cross_entropy_with_logits(grip, arm[:, 18].clamp(0, 1))
        loss = (
            0.18 * px
            + 0.07 * heat
            + 3.0 * cp
            + 0.7 * angle
            + 0.35 * pos
            + 0.06 * vel
            + 0.48 * opened
            + 0.08 * contact
        )
        return loss, torch.stack([loss, px, cp, angle, pos, vel, opened, contact]).detach()


def load(file):
    data = torch.load(file, map_location="cpu", weights_only=True)
    assert data["step"] == data["steps"] - 1
    m = ArmSight(**data["config"])
    m.load_state_dict(data["model"])
    m.to(memory_format=torch.channels_last)
    return m.requires_grad_(False).eval()
