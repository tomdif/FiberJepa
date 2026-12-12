"""Predict motion and a future embedding in a moving contact frame.

The approach axis points from the pusher toward the centre of the visible
area. Each query reports both potential contacts along the free stroke.
All geometry is measured in pixels. This module has no simulation imports.
"""

import torch
from torch import nn

from fiber.pro.model import SurfaceJEPA, local, next_state, rot
from fiber.pro.search import unit


def descriptor(centers, radii):
    a = radii.prod(-1)
    var = ((centers.square() + radii.square() / 3.0).sum(-1) * a).sum(-1, keepdim=True)
    return (var / a.sum(-1, keepdim=True).clamp_min(1.0)).clamp_min(4.0).sqrt()


def query(r, axis, centers, radii, scale):
    delta = r[..., None, :] - centers
    outside = delta.abs() - radii
    gap = outside.clamp_min(0.0)
    length = (gap.square().sum(-1) + 0.01).sqrt()
    normal = gap * delta.sign() / length[..., None]
    tang = local(normal, axis[..., None, :])
    distance = length - 6.56 + outside.amax(-1).clamp_max(0.0)
    lever = (normal[..., 1] * r[..., 0:1] - normal[..., 0] * r[..., 1:2]) / scale
    return torch.cat(
        [
            tang.flatten(-2),
            distance.clamp(-12.0, 24.0) / 12.0,
            (3.0 - distance).clamp(0.0, 8.0) / 3.0,
            lever.clamp(-2.0, 2.0),
        ],
        -1,
    ), distance


class FrameJEPA(SurfaceJEPA):
    """Shared contact response in radial and tangential coordinates."""

    def __init__(self, width=160, latent=32):
        super().__init__(width=width, latent=latent)
        self.register_buffer(
            "signs", torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        )
        self.encoder = nn.Sequential(nn.Linear(34, 96), nn.SiLU(), nn.Linear(96, latent))
        self.update = nn.Sequential(
            nn.Linear(34 + latent + 38, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, latent + 5),
        )

    def parts(self, x):
        if x.shape[-1] == 15:
            return self.offset, self.radius
        z = x[..., 15:23].detach().unflatten(-1, (2, 4))
        return z[..., :2], z[..., 2:]

    def ink(self, x):
        p = x[..., :2]
        b = x[..., 2:4]
        t = x[..., 4:6]
        r = local(p - b, t)
        axis = unit(-r)
        world = rot(axis, t)
        centers, radii = self.parts(x)
        scale = descriptor(centers, radii)
        view, d = query(r, axis, centers, radii, scale)
        # Integrate corner pressure vectors and their moments at two distances.
        corners = (centers[..., None, :] + radii[..., None, :] * self.signs).flatten(-3, -2)
        arms = rot(corners, t[..., None, :])
        pos = b[..., None, :] + arms - 111.5

        def wall(radius, norm):
            q = -pos.sign() * ((pos.abs() - radius) / norm).clamp(0.0, 1.35)
            weight = q.abs().sum(-1, keepdim=True)
            normal = local(q.sum(-2), world)
            center = local((arms * weight).sum(-2), world) / 25.0
            lever = (q[..., 1] * arms[..., 0] - q[..., 0] * arms[..., 1]).sum(
                -1, keepdim=True
            ) / 25.0
            return torch.cat([normal, center, lever], -1)

        rim = 111.5 - p
        border = local(rim.sign() * (rim.abs() - 82.0).clamp(0.0, 26.0), world) / 20.0
        hist = local(x[..., 6:14].unflatten(-1, (4, 2)), world[..., None, :]).flatten(-2)
        hist = torch.cat([hist[..., :4], hist[..., 4:] / 15.0, x[..., 14:15] * 3.0], -1)
        size = scale.expand_as(d[..., :1])
        f = torch.cat(
            [
                view,
                wall(88.0, 20.0),
                wall(103.0, 6.0),
                border,
                hist,
                r.norm(dim=-1, keepdim=True).clamp_max(64.0) / 25.0,
                size / 15.0,
                d.amin(-1, keepdim=True).clamp(-10.0, 15.0) / 8.0,
            ],
            -1,
        )
        return f, d, r, axis, world, centers, radii, scale

    def features(self, x):
        return self.ink(x)[:2]

    def step(self, x, u):
        f, d0, r, axis, world, c, w, s = self.ink(x)
        p = x[..., :2]
        b = x[..., 2:4]
        t = x[..., 4:6]
        carry = x[..., 6:8] @ self.kernel[1] + x[..., 8:10] @ self.kernel[2]
        q = (p + u @ self.kernel[0] + carry).clamp(9.3, 213.6)
        stroke = local(q - p, t)
        a, d1 = query(r + stroke * 0.33, axis, c, w, s)
        m, d2 = query(r + stroke * 0.67, axis, c, w, s)
        e, d3 = query(r + stroke, axis, c, w, s)
        dyn = torch.cat(
            [
                a,
                m,
                e,
                local(u, world),
                local(q - p, world) / 14.0,
                local(carry, world) / 5.0,
                (d3 - d0) / 16.0,
            ],
            -1,
        )
        z = self.encoder(f)
        code = self.update(torch.cat([z, f, dyn], -1))
        near = torch.minimum(torch.minimum(d0, d1), torch.minimum(d2, d3)).amin(-1, keepdim=True)
        active = ((5.0 - near) * 0.25).clamp(0.0, 1.0)
        # A trapped object can arrest the arm even far from the outer wall.
        px = (q + rot(code[..., :2] * 5.0, world)).clamp(9.0, 214.0)
        shift = rot(code[..., 2:4] * 6.0 * active, world)
        yaw = code[..., 4:5] * 0.28 * active
        if hasattr(self, "gain"):
            yaw = yaw * self.gain
        frame = rot(t, torch.cat([yaw.cos(), yaw.sin()], -1))
        y = next_state(x, torch.cat([px, b + shift, frame], -1), u)
        if x.shape[-1] > 15:
            y = torch.cat([y, x[..., 15:].detach()], -1)
        return y, z + code[..., 5:]
