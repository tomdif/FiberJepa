"""Describe each candidate and the alternative paths passing near it.

This module only consumes score predictions, proposal queries and geometry.
There is no target position or road map in the released prediction cache.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from experiments.transfer.records import require

OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))


def pairwise(plan):
    """Along-track and cross-track displacement between synchronized samples."""
    xy = plan[..., :2]
    theta = plan[..., 2]
    forward = torch.stack([theta.cos(), theta.sin()], -1)
    avg = (forward[:, :, None] + forward[:, None, :]) * 0.5
    side = torch.stack((-avg[..., 1], avg[..., 0]), -1)
    delta = xy[:, None, :] - xy[:, :, None]
    return (delta * avg).sum(-1), (delta * side).sum(-1)


def weights(plan):
    """Leave each path out and ask how alternatives near nine offsets behave."""
    along, side = pairwise(plan)
    d = plan.shape[1]
    mask = torch.eye(d, dtype=torch.bool, device=plan.device)
    fields = []
    # Scale displacement with time elapsed along the four-second proposal.
    ramp = torch.linspace(1 / 8, 1, 8, device=plan.device)
    for a, b in OFFSETS:
        dist = ((along - 4 * a * ramp) / 2.0).square() + ((side - b * ramp) / 0.50).square()
        cost = (1 + dist.mean(-1)).log()
        fields.append((-2.5 * cost).masked_fill(mask, -torch.inf).softmax(-1))
    return torch.stack(fields, 2)


def native_views(plan, score):
    along, side = pairwise(plan)
    dist = (along.square() + side.square()).sqrt().mean(-1)
    gap = score.amax(-1, keepdim=True) - score
    confidence = (-35 * gap).softmax(-1)
    center = (dist * confidence[:, None, :]).sum(-1)
    return score - 0.02 * center


def logit(p):
    return torch.logit(p, eps=0.0001)


def scores(x):
    best = x.amax(1, keepdim=True)
    gap = best - x
    rank = (
        (x[:, None, :] > x[:, :, None]).float() + 0.5 * (x[:, None, :] == x[:, :, None]).float()
    ).mean(-1)
    return [
        x,
        logit(x),
        gap,
        rank,
        torch.log1p(100 * gap),
        torch.exp(-40 * gap),
        x - x.mean(1, keepdim=True),
        best.expand_as(x),
    ]


def kinematics(plan):
    xy = plan[..., :2]
    diff = torch.diff(xy, dim=2, prepend=torch.zeros_like(xy[:, :, :1]))
    speed = diff.norm(dim=-1)
    length = speed.sum(-1)
    accel = diff.diff(dim=2).norm(dim=-1)
    turn = plan[..., 2]
    angular = turn.diff(dim=2)
    return [
        length,
        torch.log1p(length),
        length / length.amax(1, keepdim=True).clamp_min(1.0),
        speed[..., 0],
        speed[..., -1],
        speed.std(-1),
        speed[..., 0] - speed[..., -1],
        accel.amax(-1),
        accel.mean(-1),
        accel.std(-1),
        xy[:, :, -1, 1].abs(),
        turn.abs().amax(-1),
        angular.abs().amax(-1),
        angular.std(-1),
        xy[:, :, -1].norm(dim=-1) - length,
    ]


def neighborhood(plan, score, query):
    along, side = pairwise(plan)
    feature = ()
    if query is not None:
        u = F.normalize(query, dim=-1)
        feature = ((1.0 - u @ u.transpose(-1, -2)).clamp_min(0),)
    dist = (along.square() + side.square()).sqrt().mean(-1)
    support = (
        dist,
        along.abs().mean(-1),
        side.abs().mean(-1),
        along.mean(-1),
        side.mean(-1).abs(),
        along[..., -1],
        side[..., -1].abs(),
        *feature,
    )
    out = []
    eye = torch.eye(plan.shape[1], device=plan.device, dtype=torch.bool)
    for temp in (0.0, 12.0, 50.0):
        probs = (score * temp).softmax(-1)
        for v in support:
            out.append((v * probs[:, None, :]).sum(-1))
    for metric in (dist, along.abs().mean(-1), side.abs().mean(-1), *feature):
        nearest = metric.masked_fill(eye, math.inf).topk(6, dim=-1, largest=False).values
        out.extend([nearest[..., 0], nearest.mean(-1)])
    for cost in (
        (along / 2).square() + (side / 0.5).square(),
        (along / 5).square() + (side / 1).square(),
    ):
        votes = (1 + cost.mean(-1)).pow(-2.5).masked_fill(eye, 0.0)
        mass = votes.sum(-1)
        p = votes / mass[..., None].clamp_min(1e-12)
        mean = (p * score[:, None, :]).sum(-1)
        out.extend(
            [
                mass,
                mean,
                score - mean,
                (p * torch.exp(30 * (score - score.amax(1, keepdim=True)))[:, None, :]).sum(-1),
            ]
        )
    return out


def signals(raw):
    n = torch.as_tensor(raw["native_score"]).float()
    plan = torch.as_tensor(raw["trajectory"]).float()
    query = torch.as_tensor(raw["query_feature"]).float()
    aux = torch.as_tensor(raw["predicted_factors"]).float()
    require(n.ndim == 2 and plan.shape == (*n.shape, 8, 3) and n.shape[1] >= 7, "Path dimensions")
    features = scores(n) + kinematics(plan) + neighborhood(plan, n, query)
    geometry = torch.stack(features, -1)
    rel = aux - aux.mean(1, keepdim=True)
    qcenter = query - query.mean(1, keepdim=True)
    basic = torch.cat(
        [query, aux, n.unsqueeze(-1), (1 - features[3]).unsqueeze(-1), plan.flatten(2)], -1
    )
    main = torch.cat([geometry, aux, rel, qcenter, plan.flatten(2)], -1)
    local = torch.stack(scores(n) + kinematics(plan) + neighborhood(plan, n, None), -1)
    blocks = dict(basic=basic, compact=geometry, path=local, main=main)
    require(all(torch.isfinite(b).all() for b in blocks.values()), "Nonfinite descriptors")
    return blocks, n, weights(plan), native_views(plan, n)


def local(raw):
    """Inference path for the selected model. No proposal query or factor input."""
    require(set(raw) == {"trajectory", "native_score"}, "Only trajectory and score")
    n = torch.as_tensor(raw["native_score"]).float()
    plan = torch.as_tensor(raw["trajectory"]).float()
    require(n.ndim == 2 and plan.shape == (*n.shape, 8, 3) and n.shape[1] >= 7, "Path dimensions")
    feat = torch.stack(scores(n) + kinematics(plan) + neighborhood(plan, n, None), -1)
    require(torch.isfinite(feat).all(), "Invalid trajectory")
    return feat, n, native_views(plan, n)
