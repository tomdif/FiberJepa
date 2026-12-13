"""Learn which part of a visual forecast error carries to another action.

The witness is the only measured trial. Context includes two model-generated
rollouts from the shared start, one per command stream. Ground-truth material,
contact, goal and the unseen outcome are deliberately absent from this module.
"""

from __future__ import annotations

import torch
from torch import nn

from fiber.pro.model import local, rot

# History, relative embedding loss, force-map objective. All modules and
# parameter counts are identical. "solo" keeps the calibrated visual memory.
ARMS = {
    "solo": (False, True, "none"),
    "motion": (True, False, "none"),
    "joint": (True, True, "none"),
    "total": (True, True, "total"),
    "sector": (True, True, "sector"),
    "mechanics": (True, False, "sector"),
}
CODE, CONTACT, TRAIL = 64, 32, 44
WIDTH = 256


def rotate(radians):
    return torch.cat((radians.cos(), radians.sin()), -1)


def delta(x, y, frame):
    """Displacement from x to y in the axes of the initial object."""
    a = local(y[..., 4:6], x[..., 4:6])
    return torch.cat(
        (
            local(y[..., :2] - x[..., :2], frame),
            local(y[..., 2:4] - x[..., 2:4], frame),
            torch.atan2(a[..., 1:2], a[..., 0:1]),
        ),
        -1,
    )


def move(x, correction, frame):
    return torch.cat(
        (
            x[..., :2] + rot(correction[..., :2], frame),
            x[..., 2:4] + rot(correction[..., 2:4], frame),
            rot(x[..., 4:6], rotate(correction[..., 4:5])),
        ),
        -1,
    )


def transfer(factual, measured, alternative, frame):
    """Full additive reuse, with the heading difference wrapped to the circle."""
    return move(alternative, delta(factual, measured, frame), frame)


def access(d, row, i, j):
    """Only use observation i. Rollouts [i, j] were generated from i's memory."""
    return dict(
        start=d["initial"][row],
        length=d["horizon"][row, None].float(),
        memory=d["history"][row, i],
        measured=d["observed"][row, i],
        actual=d["encoded"][row, i].float(),
        seen=d["rollout"][row, i, i],
        witness=d["tokens"][row, i, i].float(),
        option=d["rollout"][row, i, j],
        proposed=d["tokens"][row, i, j].float(),
        shared=d["common"][row, i, j, None].float(),
        divergence=d["distance"][row, i, j, None],
    )


class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        # Initial pose and shape (14), calibrated memory (16), length (1),
        # two measures of route divergence, two SE(2) differences with finger
        # (10) and three visual records (324). Inputs are shared across heads.
        self.trunk = nn.Sequential(
            nn.Linear(43 + 3 * (CODE + TRAIL), WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
        )
        self.contrast = nn.Linear(WIDTH, CODE + 2)
        self.impulse = nn.Linear(WIDTH, CONTACT)
        self.residual = nn.Sequential(
            nn.Linear(WIDTH + CODE + CONTACT, 128), nn.SiLU(), nn.Linear(128, 8)
        )
        for l in (self.residual[-1], self.contrast):
            nn.init.zeros_(l.bias)
            nn.init.zeros_(l.weight)
        self.register_buffer("units", torch.tensor([20.0, 20.0, 20.0, 20.0, 0.85]))

    def forward(self, x, paired=True):
        t = x["length"] / 21.0
        a = x["start"]
        frame = a[..., 4:6]
        init = torch.cat(((a[..., :4] - 111.5) / 90, frame, a[..., 15:23] / 25), -1)
        miss = delta(x["seen"], x["measured"], frame)
        witness = x["witness"]
        measured = x["actual"]
        cond = torch.cat(
            (
                x["shared"] / x["length"],
                x["divergence"] * 3,
                miss / self.units,
                delta(x["seen"], x["option"], frame) / self.units,
                witness,
                measured - witness,
            ),
            -1,
        )
        if not paired:
            cond = torch.zeros_like(cond)
            miss = torch.zeros_like(miss)
        f = torch.cat((init, x["memory"], t, x["proposed"], cond), -1)
        h = self.trunk(f.clamp(-6, 6))
        # Start with the open-loop difference between two predicted paths.
        # Interpolate the witness discrepancy independently for endpoint and
        # mean code, then predict a new difference in the same frozen space.
        contrast = self.contrast(h)
        alpha = (contrast[..., CODE:] - 1.5).sigmoid().repeat_interleave(CODE // 2, -1)
        z0 = x["proposed"][..., :CODE]
        residual = contrast[..., :CODE]
        if paired:
            change = z0 - witness[..., :CODE] + residual
            discrepancy = measured[..., :CODE] - witness[..., :CODE]
            z = measured[..., :CODE] + change - (1.0 - alpha) * discrepancy
        else:
            z = z0 + residual
        field = self.impulse(h)
        readout = self.residual(torch.cat((h, z - z0, field), -1))
        weight = (readout[..., 5:] - 1.5).sigmoid()
        gain = torch.cat(
            (weight[..., :1].expand(-1, 2), weight[..., 1:2].expand(-1, 2), weight[..., 2:]), -1
        )
        extra = readout[..., :5].tanh() * self.units * t
        new = move(x["option"], gain * miss + extra, frame)
        return new, z, field, weight
