"""Prospective scores and observed outcomes for a shared set of offers."""

from __future__ import annotations

import torch

from fiber.branch.bank import endpoint, goal_errors
from fiber.orbit.planner import trigonometry
from fiber.pro.model import rot

from .opportunity import value


def shifted(forecast, dy, offset):
    # Convert the residual in the forecast's local origin frame back to the
    # center-of-mass coordinates used by the policy. No hidden data.
    a = forecast[..., 4:6]
    d = dy.clamp(-4.0, 4.0) * 20.0
    axis = rot(trigonometry(d[..., 4] * (torch.pi / 180.0)), a)
    hand = forecast[..., :2] + rot(d[..., :2], a)
    center = forecast[..., 2:4] + rot(d[..., 2:4], a) + rot(offset, axis) - rot(offset, a)
    return torch.cat([hand, center, axis, forecast[..., 6:8]], -1)


def nominate(mode, y, g, o, cost, out, mask, mix=1.0):
    """Larger utility wins. Recover a motion-only estimate in board units."""
    p, m, _ = out
    if mode == "bank":
        new = -cost
    else:
        forecast = y[:, :, 4]
        corrected = shifted(forecast, m, o[:, None])
        local = -endpoint(corrected, g[:, None], o[:, None])
        if mode == "motion":
            new = local
        else:
            # Include only small and bounded tie breakers.
            new = p + 0.001 * local.clamp(-75.0, 75.0)
        prior = (-cost / 95.0).tanh()
        new = new * mix + (1.0 - mix) * prior
    return new.masked_fill(~mask, -1.0e5)


def metrics(grade, soft, score, mask):
    """The second decision can be fixed to the original planner or left free."""
    take = score.masked_fill(~mask, -1.0e5).argmax(-1)
    rows = torch.arange(len(take), device=take.device)
    u = value(grade, soft)
    early = grade[..., 0].bool()
    regular = early | grade[..., 1].bool()
    available = early | grade[..., 2].bool()
    target = u.masked_fill(~mask, -1.0e5).amax(1)
    return dict(
        choice=take,
        early=early[rows, take],
        regular=regular[rows, take],
        available=available[rows, take],
        utility=u[rows, take],
        regret=target - u[rows, take],
        best=(regular & mask).any(1),
        offered=(available & mask).any(1),
    )


def alternatives(grade, soft, valid, score, terminal, g, o, output, tag):
    utility, dy, _ = output
    pose = shifted(terminal, dy, o[:, None])
    local = endpoint(pose, g[:, None], o[:, None])
    distance = goal_errors(pose, g[:, None], o[:, None])[1]
    results = {}

    def get(name, s):
        results[name] = metrics(grade, soft, s, valid)

    if tag == "bank":
        get("bank", -score)
        get("gap", -goal_errors(terminal, g[:, None], o[:, None])[1])
        get("endpoint", -endpoint(terminal, g[:, None], o[:, None]))
    elif tag == "motion":
        get("motion", -local)
        get("gap_motion", -distance)
    else:
        get(tag, utility + 0.001 * (-local).clamp(-75.0, 75.0))
    return results
