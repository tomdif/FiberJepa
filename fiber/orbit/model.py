"""Forecast a contact from the pusher response and visible shape.

All positions are in a 512-unit overhead view. A state has fingertip
position, shape center, (cos, sin) of orientation, and fingertip velocity.
A proposal is a sequence of relative commands, one unit per 100 pixels.
The moving local frame points from shape center to fingertip.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fiber.pro.model import local, rot

HOME = Path("models/orbit")


def unit(x):
    return F.normalize(x, dim=-1, eps=1.0e-6)


def cross(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def surface(xy, axis, boxes):
    """Closest boundary normal, gap, torque and proximity of a second face."""
    r = xy[..., None, :] - boxes[..., :2]
    q = r.abs() - boxes[..., 2:]
    outside = q.relu()
    distance = outside.norm(dim=-1) + q.amax(-1).clamp_max(0) - 15
    # Use the closest face even when a hypothetical stroke enters the solid.
    nearer = q.amax(-1, keepdim=True)
    normal = unit(torch.where(nearer > 0, outside, (q == nearer).float()) * r.sign())
    gap, index = distance.min(-1)
    sel = index[..., None, None].expand(*index.shape, 1, 2)
    vec = normal.gather(-2, sel).squeeze(-2)
    corner = q.gather(-2, sel).squeeze(-2).amin(-1)
    lever = cross(xy, vec)
    other = distance.amax(-1)
    features = torch.stack(
        [
            gap.clamp(-32, 64) / 32,
            (4 - gap).clamp(0, 12) / 6,
            lever / 50,
            corner.clamp(-45, 20) / 35,
            other.clamp(-16, 32) / 32,
        ],
        -1,
    )
    return torch.cat([local(vec, axis), features], -1), gap


def boundary(x, boxes, world, signs):
    corners = boxes[..., :2].unsqueeze(-2) + boxes[..., 2:].unsqueeze(-2) * signs
    offsets = rot(corners.flatten(-3, -2), x[..., None, 4:6])
    q = x[..., None, 2:4] + offsets - 255.5
    push = -q.sign() * ((q.abs() - 216) / 33).clamp(0, 1.5)
    torque = cross(offsets, push).mean(-1, keepdim=True)
    return torch.cat((local(push.mean(-2), world), torque / 55), -1)


class Contact(nn.Module):
    """Learn pose increments and the next contact embedding from shared features."""

    def __init__(self, width=128, latent=24):
        super().__init__()
        self.register_buffer("response", torch.zeros(2, 2))
        self.register_buffer("portion", torch.tensor([0.32, 0.67, 1.0])[:, None])
        self.register_buffer(
            "signs", torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        )
        self.encoder = nn.Sequential(
            nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, latent), nn.LayerNorm(latent)
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent + 14 + 23, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, latent + 3),
        )

    def observe(self, x, boxes):
        arm = x[..., :2] - x[..., 2:4]
        world = unit(arm)
        axis = local(world, x[..., 4:6])
        point = local(arm, x[..., 4:6])
        view, gap = surface(point, axis, boxes)
        border = boundary(x, boxes, world, self.signs)
        z = torch.cat(
            [
                view,
                arm.norm(dim=-1, keepdim=True).clamp_max(200) / 80,
                local(x[..., 6:8], world) / 340,
                border,
                (gap < 2).float().unsqueeze(-1),
            ],
            -1,
        )
        return z, world, axis, point, gap

    def inputs(self, x, u, boxes):
        state, world, axis, point, initial = self.observe(x, boxes)
        shift = self.response[0, 0] * 100 * u + self.response[1, 0] * x[..., 6:8]
        v = self.response[0, 1] * 100 * u + self.response[1, 1] * x[..., 6:8]
        line = point.unsqueeze(-2) + local(shift, x[..., 4:6]).unsqueeze(-2) * self.portion
        seen, gaps = surface(line, axis.unsqueeze(-2), boxes.unsqueeze(-3))
        command = torch.cat([local(shift, world) / 30, seen.flatten(-2)], -1)
        near = torch.minimum(initial, gaps.amin(-1))
        # Far from the pusher there is no evidence of a contact. Ten
        # units leave room for a curved trajectory between samples.
        gate = ((10 - near) / 7).clamp(0, 1)
        return state, command, world, shift, v, gate

    def forward(self, state, command):
        latent = self.encoder(state)
        y = self.predictor(torch.cat([state, latent, command], -1))
        return y, latent

    def advance(self, x, u, boxes):
        state, command, world, shift, v, gate = self.inputs(x, u, boxes)
        y, latent = self(state, command)
        delta = rot(y[..., :2], world) * gate[..., None] * 22
        turn = y[..., 2] * gate * 0.32
        angle = rot(torch.stack((turn.cos(), turn.sin()), -1), x[..., 4:6])
        pred = torch.cat([x[..., :2] + shift, x[..., 2:4] + delta, angle, v], -1)
        return pred, y[..., 3:], latent

    def rollout(self, x, actions, boxes):
        seq = []
        for i in range(actions.shape[-2]):
            x, _, _ = self.advance(x, actions[..., i, :], boxes)
            seq.append(x)
        return torch.stack(seq, -2)


def load(fit, device="cpu", root=HOME, motion_only=False):
    name = "motion" if motion_only else "orbit"
    saved = torch.load(root / f"{name}_{fit}.pt", map_location="cpu", weights_only=True)
    if saved["seed"] != fit or bool(saved.get("motion_only", False)) != motion_only:
        raise ValueError("Wrong training condition")
    model = Contact()
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False)
