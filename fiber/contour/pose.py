"""Resolve rotation using the *relative* phases of several outline moments."""

import math

import torch

from fiber.pro.model import local, rot
from fiber.pro.search import circle


class PhaseSensor:
    def __init__(self, raw, device):
        self.raw = raw
        self.coord = torch.arange(224, device=device, dtype=torch.float)
        self.orders = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)[None, None]
        self.roots = torch.tensor([0.0, 2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0], device=device)
        self.phase = None

    def moments(self, im, z):
        r = im[..., 0].float()
        b = im[..., 2].float()
        chroma = b - r
        x = (self.coord - z[:, 2:3]) / 22.0
        y = (self.coord - z[:, 3:4]) / 22.0
        disc = x.square()[:, None, :] + y.square()[:, :, None] < (47 / 22) ** 2
        t = ((chroma > 17) & (chroma < 66) & (r < 190) & (b < 228) & disc).float()

        def powers(u):
            return torch.stack([torch.ones_like(u), u, u.square(), u**3, u**4], -1)

        m = powers(y).transpose(-2, -1) @ (t @ powers(x))
        m = m / m[:, 0:1, 0:1].clamp_min(1.0)
        real = torch.stack(
            [
                m[:, 0, 3] + m[:, 2, 1],
                m[:, 0, 2] - m[:, 2, 0],
                m[:, 0, 3] - 3 * m[:, 2, 1],
                m[:, 0, 4] - 6 * m[:, 2, 2] + m[:, 4, 0],
            ],
            1,
        )
        imag = torch.stack(
            [
                m[:, 3, 0] + m[:, 1, 2],
                2 * m[:, 1, 1],
                3 * m[:, 1, 2] - m[:, 3, 0],
                4 * (m[:, 1, 3] - m[:, 3, 1]),
            ],
            1,
        )
        return torch.stack([real, imag], -1)

    def calibrate(self, goals, geometry):
        self.reference = self.moments(goals, self.raw(goals))
        self.phase = geometry[:, :2]

    def __call__(self, im):
        z = self.raw(im)
        d = local(self.moments(im, z), self.reference)
        angle = torch.atan2(d[:, 2:3, 1], d[:, 2:3, 0]) / 3.0 + self.roots
        # Select the branch supported by the asymmetric shape, its inertia
        # ellipse and its edges. Update within the preferred branch.
        a = angle[:, :, None] * self.orders
        corr = d[:, None, :, 0] * a.cos() + d[:, None, :, 1] * a.sin()
        i = corr.sum(-1).argmax(1, keepdim=True)
        angle = angle.gather(1, i)
        base = circle((angle[:, :, None] * self.orders).transpose(1, 2))
        diff = local(d, base)
        k = self.orders[:, 0]
        step = (diff[..., 1] * k).sum(-1, keepdim=True) / (diff.norm(dim=-1) * k.square()).sum(
            -1, keepdim=True
        ).clamp_min(1.0e-6)
        phase = rot(self.phase, circle(angle + step.clamp(-0.12, 0.12)))
        return torch.cat([z[:, :4], phase], 1)
