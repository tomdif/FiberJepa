"""A bounded update for recurrent visual forecasts in normalized coordinates."""

from __future__ import annotations

import torch
from torch import nn

from .interaction import Interaction
from .parts import conjugate, product


class Limit(nn.Module):
    def forward(self, x):
        return torch.cat(
            (
                2.5 * torch.tanh(x[..., :3] / 2.5),
                x[..., 3:4].clamp(-2, 3),
                x[..., 4:],
            ),
            -1,
        )


class Local(Interaction):
    def __init__(self):
        super().__init__()
        self.effect.append(Limit())


def changes(sequence):
    a, b = sequence[..., :-1, :], sequence[..., 1:, :]
    shift = b[..., 2:4] - a[..., 2:4]
    turn = product(b[..., 4:6], conjugate(a[..., 4:6]))
    return torch.cat((shift, torch.atan2(turn[..., 1:2], turn[..., 0:1])), -1)


def previous_motion(sequence):
    delta = changes(sequence)
    return torch.cat((torch.zeros_like(delta[..., :1, :]), delta[..., :-1, :]), -2)
