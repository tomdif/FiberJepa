"""Measure local visual motion with the same color basis in every environment."""

from __future__ import annotations

import torch
from torch import nn

from .color import SIDE, N

FEATURES = 10


def product(a, b):
    """Complex multiplication in two real coordinates."""
    x, y = a.unbind(-1)
    u, v = b.unbind(-1)
    return torch.stack((x * u - y * v, x * v + y * u), -1)


def conjugate(z):
    return torch.stack((z[..., 0], -z[..., 1]), -1)


def direction(x, floor):
    """Downweight low-amplitude harmonic orientations."""
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + floor**2)


class Parts(nn.Module):
    """Unlabeled color regions at camera resolution, with rotation harmonics.

    A second-order harmonic has period pi, a third-order harmonic has period
    2*pi/3. Multiplying the third by the conjugate of the second produces
    a first-order orientation cue, whenever both harmonics are observable.
    """

    def __init__(self, colors):
        super().__init__()
        c = torch.as_tensor(colors, dtype=torch.float32)
        if tuple(c.shape) != (N, 3):
            raise ValueError("Color basis")
        self.register_buffer("palette", c.detach().clone())
        aux = torch.linspace(-1, 1, SIDE)
        y, x = torch.meshgrid(aux, aux, indexing="ij")
        moments = torch.stack(
            (
                torch.ones_like(x),
                x,
                y,
                x * x,
                y * y,
                x * y,
                x**3 - 3 * x * y * y,
                3 * x * x * y - y**3,
            ),
            -1,
        )
        self.register_buffer("support", moments.flatten(0, 1))

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1:] != (SIDE, SIDE, 3):
            raise ValueError("Expected common RGB resolution")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            values = rgb.flatten(1, 2).float() - 128
            c = self.palette - 128
            weights = (2 * (values @ c.T) - c.square().sum(-1)) / 85
            masks = weights.softmax(-1)
            m = masks.transpose(1, 2) @ self.support
            mass = m[..., 0]
            valid = mass >= 2.0
            x, y, xx, yy, xy, r, i = (m[..., 1:] / mass[..., None].clamp_min(2)).unbind(-1)
            ax = (xx - x * x).clamp(min=0)
            ay = (yy - y * y).clamp(min=0)
            cov = xy - x * y
            trace = (ax + ay).clamp(min=0.0001)
            second = torch.stack((ax - ay, 2 * cov), -1) / trace[..., None]
            re = r - 3 * (x * (xx - yy) - 2 * y * xy) + 2 * (x**3 - 3 * x * y * y)
            im = i - 3 * (y * (xx - yy) + 2 * x * xy) + 2 * (3 * x * x * y - y**3)
            third = (torch.stack((re, im), -1) / trace[..., None].pow(1.5)).clamp(-2, 2)
            axis = product(direction(third, 0.12), conjugate(direction(second, 0.09)))
            features = torch.cat(
                (torch.stack((mass.log1p(), x, y, trace.sqrt()), -1), second, third, axis), -1
            )
            return features * valid[..., None]
