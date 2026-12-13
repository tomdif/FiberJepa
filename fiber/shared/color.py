"""Class-agnostic image measurements from a shared, fitted color palette."""

from __future__ import annotations

import torch
from torch import nn

N = 24
SIDE = 112
FEATURES = 8
WIDTH = FEATURES * N


class Regions(nn.Module):
    """Get the mass, center, covariance and angular asymmetry of each color."""

    def __init__(self, colors):
        super().__init__()
        centers = torch.as_tensor(colors, dtype=torch.float32)
        if centers.shape != (N, 3):
            raise ValueError("Palette shape")
        self.register_buffer("colors", centers.clone())
        axis = torch.linspace(-1.0, 1.0, SIDE // 2)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        basis = torch.stack(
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
            dim=-1,
        )
        self.register_buffer("basis", basis.flatten(0, 1))

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (SIDE, SIDE, 3):
            raise ValueError("Expected a batch of 112 by 112 RGB frames")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            # Use a common temperature in RGB units. Constants independent
            # of the color center cancel when applying the softmax.
            u = rgb.reshape(-1, SIDE // 2, 2, SIDE // 2, 2, 3).float().mean((2, 4))
            u = u.flatten(1, 2) - 128
            c = self.colors - 128
            scores = 2 * (u @ c.T) - c.square().sum(1)
            masks = (scores / 160).softmax(-1)
            m = masks.transpose(1, 2) @ self.basis
            mass = m[..., 0]
            weight = mass / (mass + 1.0)
            stats = m[..., 1:] / mass[..., None].clamp_min(0.001)
            x, y, xx, yy, xy, r, i = stats.unbind(-1)
            vx = (xx - x * x).clamp_min(0)
            vy = (yy - y * y).clamp_min(0)
            cov = xy - x * y
            # E[(X+iY - center)^3] in Cartesian coordinates
            re = r - 3 * (x * (xx - yy) - 2 * y * xy) + 2 * (x**3 - 3 * x * y * y)
            im = i - 3 * (y * (xx - yy) + 2 * x * xy) + 2 * (3 * x * x * y - y**3)
            norm = (vx + vy + 0.005).pow(1.5)
            result = torch.stack(
                (
                    mass.log1p() / 5,
                    x,
                    y,
                    2 * vx,
                    2 * vy,
                    4 * cov,
                    (re / norm).tanh(),
                    (im / norm).tanh(),
                ),
                dim=-1,
            )
            return (result * weight[..., None]).flatten(1)
