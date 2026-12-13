"""Equivariant features for goal-conditioned subgoals and time estimates.

The horizontal axis points from the object's center to its desired center.
Reflect the vertical axis so the requested turn is nonnegative. This makes
a reflected experiment identical up to the transformation of the table.
"""

from __future__ import annotations

import torch

from fiber.pro.model import local, rot
from fiber.pro.search import unit


def axes(x, g):
    b = x[..., 2:4]
    d = g[..., 2:4] - b
    phi = local(g[..., 4:6], x[..., 4:6])
    flip = torch.where(phi[..., 1:2] < 0, -1.0, 1.0)
    basis = unit(torch.where(d.square().sum(-1, keepdim=True) > 0.025, d, x[..., 4:6]))
    return basis, torch.cat([torch.ones_like(flip), flip], -1)


def encode(x, g, boxes):
    """Take state [...,15], goal [...,6] and relative boxes [...,8]."""
    p, b, t = x[..., :2], x[..., 2:4], x[..., 4:6]
    goal = g[..., 2:4].expand_as(b)
    direction, mirror = axes(x, g)
    side = mirror.flip(-1)
    phase = local(g[..., 4:6], t) * mirror
    yaw = torch.atan2(phase[..., 1:], phase[..., :1])
    d = goal - b
    length = d.norm(dim=-1, keepdim=True)

    def vec(v):
        return local(v, direction) * mirror

    # The local silhouette is reflected along its x coordinate. Body and
    # table orientations preserve all four equivalent board rotations.
    pair = boxes.expand(*x.shape[:-1], 8).unflatten(-1, (2, 4))
    centers, radii = pair[..., :2], pair[..., 2:]
    canonical = (
        torch.cat((centers * side[..., None, :], radii), -1).flatten(-2).expand(*x.shape[:-1], -1)
    )
    arm = p - b
    box = local(arm, t)[..., None, :] - centers
    q = box.abs() - radii
    outside = q.clamp_min(0)
    gap = outside.norm(dim=-1) - 6.56 + q.amax(-1).clamp_max(0.0)
    normals = rot(unit(outside * box.sign()), t[..., None, :])
    along = local(normals, direction[..., None, :]) * mirror[..., None, :]
    ortho = local(t, direction) * side
    v2 = rot(direction, direction)
    quad = rot(v2, v2) * mirror
    approach = arm + direction * 22.0
    velocity = x[..., 6:8]
    goal_dist = d.abs().amax(-1, keepdim=True)
    arrival = approach.abs().amax(-1, keepdim=True)
    ahead = vec(arm)
    length_p = arm.norm(dim=-1, keepdim=True)
    # Relative measurements and rough travel times all stay O(1).
    return torch.cat(
        [
            vec(b - 111.5) / 92.0,
            vec(goal - 111.5) / 92.0,
            quad,
            ortho,
            phase,
            yaw / 2.0,
            vec(arm) / 90.0,
            vec(unit(arm)),
            vec(velocity),
            vec(x[..., 8:10]),
            vec(x[..., 10:12]) / 18.0,
            vec(x[..., 12:14]) / 18.0,
            x[..., 14:15] * mirror[..., 1:] * 2.0,
            length_p / 120.0,
            length / 120.0,
            goal_dist / 120.0,
            arrival / 120.0,
            (goal_dist + arrival) / 210.0,
            (length / 25.0).clamp_max(1.0),
            (yaw / 0.6).clamp_max(1.0),
            (length - 8.75).clamp(-12.0, 12.0) / 12.0,
            (yaw - 0.349).clamp(-0.4, 0.4) / 0.4,
            (ahead / 35.0).clamp(-1.0, 1.0),
            canonical / 25.0,
            gap.clamp(-8.0, 36.0) / 24.0,
            along.flatten(-2),
            (111.5 - (b - 111.5).abs().amax(-1, keepdim=True)).clamp_max(50.0) / 50.0,
            (111.5 - (goal - 111.5).abs().amax(-1, keepdim=True)).clamp_max(50.0) / 50.0,
            (111.5 - (p - 111.5).abs().amax(-1, keepdim=True)).clamp_max(25.0) / 25.0,
        ],
        -1,
    )


def coordinates(a, basis, mirror):
    return local(a, basis[..., None, :]) * mirror[..., None, :]


def commands(z, basis, mirror):
    return rot(z * mirror[..., None, :], basis[..., None, :])


def features():
    x = torch.zeros((1, 15))
    x[:, 4] = 1.0
    return encode(x, x[:, :6], torch.zeros((1, 8))).shape[-1]
