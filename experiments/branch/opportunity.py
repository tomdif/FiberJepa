"""Targets for a predictive embedding of achievable follow-up motions.

Compute these only from the training trees, never inside a controller. A
query translates the hand, shape or desired orientation. It does not change
the simulator, generate physics labels for new commands, or modify a test.
"""

from __future__ import annotations

import torch
from torch import nn

from fiber.branch.features import difference, unique

DEPTH = 40
SCALES = (10.0, 20.0, 36.0, 72.0, 128.0)


def errors(data):
    goal = data["target"][:, None]
    o = data["offset"][:, None]
    m = difference(data["middle"], goal, o)
    e = difference(data["end"], goal[:, :, None], o[:, :, None])
    return m, e


def gap(diff):
    angle = (diff[..., 4] + 180.0).remainder(360.0) - 180.0
    return torch.maximum(diff[..., :4].norm(dim=-1), angle.abs())


def shifts(x):
    # Coordinates are hand x,y, origin x,y in board units and degrees.
    axes = torch.eye(5, device=x.device, dtype=x.dtype)
    return torch.cat([axes[:1] * 0.0, axes * 15.0, -axes * 15.0, axes * 45.0, -axes * 45.0])


def fingerprint(m, e, more):
    """Closeness of the immediate, average and best outcomes to nearby poses.

    A finite set of queries is used to encode a directed reachable set, not
    to estimate its physical volume or the optimum over arbitrary actions.
    """
    delta = shifts(m)
    width = m.new_tensor(SCALES)

    def features(v):
        return 1.0 / (1.0 + (gap(v.unsqueeze(-2) - delta).unsqueeze(-1) / width).square())

    p = features(m)
    future = features(e)
    w = more[..., None, None].to(future.dtype)
    mean = (w * future).sum(-3) / w.sum(-3).clamp_min(1.0)
    peak = (w * future).amax(-3)
    return torch.cat([z.flatten(-2) for z in (p, mean, peak)], -1)


def labels(data):
    mid, ends = errors(data)
    mask = unique(data["plan"])
    more = unique(data["continuations"])
    a = gap(mid)
    b = gap(ends)
    first = (a < 20.0).float()
    follow = (b < 20.0).float() * more
    grade = torch.stack([first, follow[..., 0], follow.amax(-1), follow.sum(-1) / more.sum(-1)], -1)
    # Soft scores give a contrast even when all eight original plans fail.
    single = 1.0 / (1.0 + (a / 41.0) ** 2)
    possibilities = 1.0 / (1.0 + (b / 41.0) ** 2) * more
    grade_soft = torch.stack(
        [
            single,
            possibilities[..., 0],
            possibilities.amax(-1),
            possibilities.sum(-1) / more.sum(-1),
        ],
        -1,
    )
    # Correct the predicted endpoint. Scales are common to all methods.
    pred = data["forecast"][:, :, 4]
    actual = data["middle"]
    motion = difference(actual, pred, data["offset"][:, None]) / 20.0
    return dict(
        valid=mask,
        more=more,
        grade=grade,
        soft=grade_soft,
        motion=motion,
        field=fingerprint(mid, ends, more),
    )


class Project(nn.Module):
    """A frozen, training-only linear encoder across a field of follow-ups.

    Fitting the projection by principal components removes arbitrary weight
    initialization and fixes the variance contributed by small components.
    """

    def __init__(self, features=315):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("basis", torch.zeros(features, DEPTH))
        self.register_buffer("scale", torch.ones(DEPTH))
        self.register_buffer("retained", torch.zeros(()))

    @torch.no_grad()
    def fit(self, x):
        x = x.double()
        center = x.mean(0)
        v = x - center
        eig, axes = torch.linalg.eigh(v.T @ v / len(v))
        score = eig.flip(0)[:DEPTH].clamp_min(0.0)
        axis = axes.flip(1)[:, :DEPTH]
        # Fix arbitrary signs for audit and reproducible training targets.
        sign = axis.gather(0, axis.abs().argmax(dim=0, keepdim=True)).sign()
        self.center.copy_(center)
        self.basis.copy_(axis * sign)
        self.scale.copy_((0.12 + score).sqrt())
        self.retained.copy_(score.sum() / eig.sum())
        return self

    def forward(self, x):
        return ((x - self.center) @ self.basis) / self.scale

    def reconstruct(self, z):
        return self.center + (z * self.scale) @ self.basis.T


def value(grade, soft):
    now, top, any_hit, mean = grade.unbind(-1)
    nxt = 0.55 * top + 0.20 * any_hit + 0.25 * mean
    close, first, best, avg = soft.unbind(-1)
    return now + (1.0 - now) * (
        0.67 * nxt + 0.11 * close + 0.12 * (0.5 * first + 0.25 * best + 0.25 * avg)
    )
