"""Features available at the current decision, with no access to the arena."""

from __future__ import annotations

import torch

from fiber.orbit.model import surface, unit
from fiber.orbit.planner import angle
from fiber.pro.model import local, rot

from .bank import STRIDE


def unique(plans):
    """Count one instance of each exactly repeated command prefix.

    Identical opening moves can have distinct imagined tails. The first
    appearance is kept before any comparison with the executed outcomes.
    """
    paths = plans[..., :STRIDE, :].contiguous().flatten(-2)
    copies = (paths.unsqueeze(-3) == paths.unsqueeze(-2)).all(-1)
    return ~copies.tril(-1).any(-1)


def difference(z, g, o):
    """Signed pose discrepancy in the target object's coordinate frame."""
    # The grading origin differs from the center on asymmetric objects.
    r = rot(o, z[..., 4:6]) - rot(o, g[..., 4:6])
    a = local(z[..., 4:6], g[..., 4:6])
    return torch.cat(
        [
            local(z[..., :2] - g[..., :2], g[..., 4:6]),
            local(z[..., 2:4] - g[..., 2:4] - r, g[..., 4:6]),
            angle(a)[..., None] * (180.0 / torch.pi),
        ],
        -1,
    )


def observed(x, g, boxes, offset, plans, y):
    """One vector per option. All five pre-command frames are forecasts except the first.

    x, goal, geometry and motion predictions are computed from the RGB
    controller. This function deliberately accepts no executed continuation.
    """
    n = plans.shape[1]
    z = torch.cat([x[:, None, None].expand(-1, n, 1, -1), y[:, :, :STRIDE]], 2)
    p = z[..., :2]
    c = z[..., 2:4]
    a = z[..., 4:6]
    hand = local(p - c, a)
    v = local(z[..., 6:8], a)
    normal, gap = surface(hand, unit(hand), boxes[:, None, None])
    near = gap[..., None]
    target = g[:, None, None]
    o = offset[:, None, None]
    r = difference(z, target, o)
    rnorm = torch.stack([r[..., :2].norm(dim=-1), r[..., 2:4].norm(dim=-1), r[..., 4].abs()], -1)
    geometry = torch.cat(
        [
            normal,
            hand / 90.0,
            v / 380.0,
            near.clamp(-15.0, 100.0) / 40.0,
            (5.0 - near).clamp(0.0, 10.0) / 5.0,
            (p - 255.5) / 250.0,
            (c - 255.5) / 250.0,
            a,
            ((p - 255.5).abs() - 220.0).relu() / 32.0,
            ((c - 255.5).abs() - 170.0).relu() / 65.0,
            r / 64.0,
            torch.asinh(r / 15.0),
            rnorm / 72.0,
            torch.exp(-rnorm / 16.0),
        ],
        -1,
    )
    move = z[:, :, 1:, :4] - z[:, :, :-1, :4]
    da = angle(local(z[:, :, 1:, 4:6], z[:, :, :-1, 4:6]))
    act = plans[:, :, :STRIDE]
    ref = a[:, :, :-1]
    strokes = torch.cat(
        [
            local(act, ref),
            local(move[..., :2], ref) / 40.0,
            local(move[..., 2:4], ref) / 22.0,
            da[..., None] / 0.4,
        ],
        -1,
    )
    e = r[:, :, -1]
    distance = torch.maximum(e[..., :4].norm(dim=-1), e[..., 4].abs())
    coarse = distance[..., None]
    closeness = torch.cat(
        [
            coarse / 72.0,
            torch.log1p(coarse / 12.0),
            ((coarse - 20.0) / 4.0).clamp(-3.0, 3.0),
            ((coarse - 20.0) / 22.0).clamp(-1.0, 1.0),
        ],
        -1,
    )
    descriptor = torch.cat([boxes.flatten(1) / 60.0, offset / 60.0, g[:, 4:6]], -1)
    return torch.cat(
        [geometry.flatten(2), strokes.flatten(2), closeness, descriptor[:, None].expand(-1, n, -1)],
        -1,
    ).clamp(-8.0, 8.0)
