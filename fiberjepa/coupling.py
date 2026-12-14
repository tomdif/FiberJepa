"""Move an object embedding by the measured part of a manipulator path.

The network sees an interval of wrist samples between two possible camera
updates. Each time step contributes a fraction of planar motion, height
change and turn. Fractions depend on scalar features only. The inferred
object displacement therefore rotates with the wrist path and is unchanged
by horizontal translations. This is a memory update after a motion, not a
forecast of a trajectory the arm has yet to execute.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn


class Update(NamedTuple):
    pose: Tensor
    fraction: Tensor


def embedding(pose: Tensor) -> Tensor:
    """Metric position and fourfold-symmetric orientation for square blocks."""
    if pose.ndim < 1 or pose.shape[-1] != 4 or not pose.is_floating_point():
        raise ValueError("Expected floating point XYZ and yaw")
    a = 4 * pose[..., 3:]
    return torch.cat((pose[..., :3], 0.005 * a.cos(), 0.005 * a.sin()), -1)


def wrist(samples: Tensor) -> Tensor:
    """Convert the 19 arm channels to metres, yaw vector, aperture and touch."""
    if samples.ndim < 2 or samples.size(-1) != 19 or not samples.is_floating_point():
        raise ValueError("Expected arm measurements")
    xyz = samples[..., 12:15] * 0.1 + samples.new_tensor([0.425, 0, 0])
    return torch.cat((xyz, samples[..., 15:19]), -1)


def edges(start, path, length):
    valid = torch.arange(path.size(1) - 1, device=path.device)[None] < (length - 1)[:, None]
    v = path[:, 1:, :3] - path[:, :-1, :3]
    prev, cur = path[:, :-1, 3:5], path[:, 1:, 3:5]
    xy = path[:, :, :2] - start[:, None, :2]
    cs = (prev * cur).sum(-1)
    sn = prev[..., 0] * cur[..., 1] - prev[..., 1] * cur[..., 0]
    turn = torch.atan2(sn, cs)
    # Both ends of an interval are available by the next camera request.
    point = torch.stack(
        (
            torch.log1p(xy.norm(dim=-1) * 40),
            10 * path[..., 2],
            10 * (path[..., 2] - start[:, None, 2]),
            path[..., 5] - 1.5,
            path[..., 6],
        ),
        -1,
    )
    interval = torch.stack(
        (10 * v[..., :2].norm(dim=-1), 10 * v[..., 2], turn.abs(), valid.float()), -1
    )
    inputs = torch.cat((point[:, :-1], point[:, 1:], interval), -1)
    return inputs.masked_fill(~valid[..., None], 0), valid, v, turn


def integrate(start, valid, velocity, turn, weight):
    w = weight.masked_fill(~valid[..., None], 0)
    xy = (velocity[..., :2] * w[..., :1]).sum(1)
    z = (velocity[..., 2] * w[..., 1]).sum(1)
    a = (turn * w[..., 2]).sum(1)
    return Update(start + torch.cat((xy, z[:, None], a[:, None]), 1), w)


class Coupling(nn.Module):
    """Learn how much of the motion transfers, including when to leave memory still."""

    def __init__(self, width=32):
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("Invalid width")
        self.start = nn.Linear(14, width)
        self.middle = nn.Linear(width * 3, width)
        self.end = nn.Linear(width * 3, 3)

    @staticmethod
    def neighbors(x):
        b = torch.zeros_like(x[:, :1])
        y = torch.cat((b, x, b), dim=1)
        return torch.cat((y[:, :-2], x, y[:, 2:]), -1)

    def forward(self, start: Tensor, path: Tensor, length: Tensor) -> Update:
        if (
            path.ndim != 3
            or path.shape[1] < 2
            or path.shape[2] != 7
            or path.dtype != torch.float32
            or start.shape != (len(path), 4)
            or start.dtype != path.dtype
            or length.shape != (len(path),)
            or length.dtype != torch.long
            or not (path.device == start.device == length.device)
            or (length < 2).any()
            or (length > path.size(1)).any()
            or not torch.isfinite(start).all()
            or not torch.isfinite(path).all()
        ):
            raise ValueError("Expected a finite initial pose, wrist samples and valid lengths")
        x, valid, v, turn = edges(start, path, length)
        h = torch.nn.functional.silu(self.start(x)) * valid[..., None]
        h = torch.nn.functional.silu(self.middle(self.neighbors(h))) * valid[..., None]
        fractions = self.end(self.neighbors(h)).sigmoid()
        return integrate(start, valid, v, turn, fractions)
