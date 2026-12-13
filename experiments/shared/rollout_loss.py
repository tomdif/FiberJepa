"""Train on uninterrupted predictions with five-command credit assignment."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.shared.interaction import shape
from fiber.shared.local import changes, previous_motion
from fiber.shared.roles import choose, pose, tapped


def forecast(net, scene, ctx, steps, continuous):
    """The carry condition never reads a measured state after the first input."""
    if steps.shape[1:] != (25, 2) or scene.shape[1:] != (25, 6):
        raise ValueError("Expected 25 successive two-dimensional steps")
    if not continuous:
        init = scene[:, ::5]
        positions = init[..., None, :2] + steps.unflatten(1, (5, 5)).cumsum(-2)
        z, c = net.rollout(init, ctx[:, None].expand(-1, 5, -1), positions, training=True)
        return z.flatten(1, 2), c.flatten(1, 2)
    z = scene[:, 0]
    velocity = torch.zeros_like(z[:, :3])
    xy = z[:, None, :2] + steps.cumsum(1)
    states, codes = [], []
    for i, point in enumerate(xy.unbind(1)):
        if i and i % 5 == 0:
            z = z.detach()
            velocity = velocity.detach()
        z, velocity, c = net.step(z, ctx, point, velocity)
        states.append(z)
        codes.append(c)
    return torch.stack(states, 1), torch.stack(codes, 1)


def objective(net, roles, sample, mask, continuous):
    """Keep all loss terms and the repeating five-step discount common to both runs."""
    colors, h, u = sample
    with torch.no_grad():
        start = colors[:, 0]
        pair = choose(colors, roles.identify(start))
        z = pose(pair)
        ctx = shape(pair[:, 0])
        context = ctx[:, None].expand(-1, 25, -1)
        scale = context[..., :1].clamp_min(0.09)
        delta = torch.cat((scale.expand(-1, -1, 2), torch.ones_like(scale)), -1)
        steps = tapped(h, u) @ roles.kernel(start)
        vis = (pair[..., 0] > 1.5).all(-1)
        w = (0.025 + roles.confidence(start)[:, None]) * (vis[:, 1:] & vis[:, :-1])
        norm = w.mean().clamp_min(0.01)
        measured = changes(z) / delta
        before = previous_motion(z) * mask[..., None]
        scene, truth = z[:, :-1], z[:, 1:]
    _, motion, _ = net.step(scene, context, scene[..., :2] + steps, before)
    error = F.smooth_l1_loss(motion / delta, measured, beta=0.035, reduction="none").sum(-1)
    active = 1 + 2 * (measured.norm(dim=-1) / 0.15).clamp_max(1)
    one = (w * active * error).mean() / norm
    pred, latent = forecast(net, scene, ctx, steps, continuous)
    xy = (pred[..., 2:4] - truth[..., 2:4]) / scale
    turn = pred[..., 4:6] - truth[..., 4:6]
    dist = (xy.square().sum(-1) + turn.square().sum(-1) + 0.0003).sqrt()
    discount = torch.arange(1, 6, device=u.device).float().rsqrt().repeat(5)
    endpoint = (w * dist).mean() / norm
    loss = 2.5 * one + (w * dist * discount).mean() / norm + 0.12 * endpoint
    target = net.encode(truth, context)
    diff = F.smooth_l1_loss(latent, target, beta=0.25, reduction="none").mean(-1)
    code = (diff * w).mean() / norm
    std = F.relu(0.4 - target.flatten(0, 1).std(0)).mean()
    total = loss + 0.055 * code + 0.03 * std
    last = (dist[:, -1] * w[:, -1]).sum() / w[:, -1].sum().clamp_min(0.01)
    return total, torch.stack((total, one, endpoint, last, code, std)).detach()
