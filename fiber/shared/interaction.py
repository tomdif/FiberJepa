"""A common motion predictor in the observed frame of a moving region.

The RGB attention network determines both regions. No named colors, outlines,
contact flags, coordinate annotations or simulator constants are required.
"""

from __future__ import annotations

import torch
from torch import nn

from .parts import conjugate, product
from .roles import tapped, unit_angle

CODE = 32
SHAPE = 9
RADIAL = 25


def rotate_back(x, frame):
    return product(x, conjugate(frame))


def shape(pair):
    first, second = pair.unbind(-2)
    # A characteristic length in normalized image coordinates.
    scale = second[..., 3:4].clamp(0.045, 0.8)
    return torch.cat(
        (
            scale,
            first[..., 3:4].clamp(0, 0.8) / scale,
            first[..., 0:1] / 8,
            second[..., 0:1] / 8,
            first[..., 4:6].norm(dim=-1, keepdim=True),
            first[..., 6:8].norm(dim=-1, keepdim=True),
            second[..., 4:6].norm(dim=-1, keepdim=True),
            second[..., 6:8].norm(dim=-1, keepdim=True),
            second[..., 8:10].norm(dim=-1, keepdim=True),
        ),
        -1,
    )


def response(start, history, commands, kernel):
    design = tapped(history, commands)
    return start[..., None, :2] + (design @ kernel).cumsum(-2)


def coordinates(z):
    return z[..., :2], z[..., 2:4], z[..., 4:6]


class Interaction(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.register_buffer("omega", torch.tensor([1.5, 3.0, 6.0, 12.0, 24.0]))
        self.encoder = nn.Sequential(nn.Linear(RADIAL + SHAPE, 96), nn.SiLU(), nn.Linear(96, CODE))
        self.effect = nn.Sequential(
            nn.Linear(RADIAL + SHAPE + CODE + 11, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 4 + CODE),
        )

    def inputs(self, z, context):
        x, p, r = coordinates(z)
        local = rotate_back(x - p, r) / context[..., :1]
        phi = (local[..., None] * self.omega).flatten(-2)
        dist = local.norm(dim=-1, keepdim=True)
        radial = torch.cat((local.clamp(-5, 5), dist.clamp(max=5), p, phi.cos(), phi.sin()), -1)
        return torch.cat((radial, context), -1), local, dist

    def encode(self, z, context):
        raw, _, _ = self.inputs(z, context)
        return self.encoder(raw).float()

    def step(self, z, context, xnew, last):
        feature, local, dist = self.inputs(z, context)
        code = self.encoder(feature)
        x, p, r = coordinates(z)
        scale = context[..., :1]
        change = rotate_back(xnew - x, r) / scale
        arrived = local + change
        previous = rotate_back(last[..., :2], r) / scale
        size = arrived.norm(dim=-1, keepdim=True)
        # The path can enter and leave a region between frames.
        slope = (local * change).sum(-1, keepdim=True)
        crossing = (-slope / (change.square().sum(-1, keepdim=True) + 1e-5)).clamp(0, 1)
        near = (local + crossing * change).norm(dim=-1, keepdim=True)
        action = torch.cat(
            (
                change,
                arrived.clamp(-5, 5),
                size.clamp(max=5),
                size - dist,
                near.clamp(max=5),
                previous,
                last[..., 2:3],
                change.norm(dim=-1, keepdim=True),
            ),
            -1,
        )
        result = self.effect(torch.cat((feature, code, action), -1)).float()
        # Effects diminish outside a neighborhood measured in image radii.
        window = (3.25 + context[..., 1:2] - near).clamp(0, 1)
        weight = window * result[..., 3:4].sigmoid()
        delta = weight * result[..., :3]
        movement = product(0.45 * scale * delta[..., :2], r)
        angle = 0.3 * delta[..., 2]
        znew = torch.cat((xnew, p + movement, product(r, unit_angle(angle))), -1)
        carry = torch.cat((movement, angle[..., None]), -1)
        return znew, carry, code.float() + result[..., 4:]

    def rollout(self, start, context, positions, *, training=False):
        previous = torch.zeros_like(start[..., :3])
        z = start
        states = []
        codes = []
        for point in positions.unbind(-2):
            z, previous, latent = self.step(z, context, point, previous)
            if training:
                states.append(z)
                codes.append(latent)
        if training:
            return torch.stack(states, -2), torch.stack(codes, -2)
        return z
