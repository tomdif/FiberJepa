"""Learning from observed pixels and recorded moves, without simulator targets."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.shared.model import CODE, shift, split

COLUMNS = (
    "loss",
    "anchor",
    "rollout",
    "forecast",
    "inverse",
    "short",
    "regularity",
    "closed",
    "remaining",
    "one_step",
)


def robust(e, beta=0.12):
    return F.smooth_l1_loss(e, torch.zeros_like(e), beta=beta)


def balanced(z):
    flat = z.flatten(0, 1)
    flat = flat - flat.mean(0)
    with torch.autocast(device_type=z.device.type, enabled=False):
        cov = (flat.T @ flat) / len(flat)
        sigma = (cov.diagonal() + 1e-4).sqrt()
        decor = 0.05 * (cov.square().sum() - cov.diagonal().square().sum()) / CODE
        return F.relu(0.8 - sigma).mean() + decor


def alignment(a, b):
    c, z = split(a - b)
    return robust(c), z.square().mean()


def history(net, x, hist, a, remember):
    # At reset use only the five available commands. After that both
    # observations and the five intervening commands have been measured.
    previous = torch.cat((x[:, :1], x[:, :-2]), 1)
    h = torch.cat((hist[:, None], a[:, :-1]), 1)
    seen = torch.zeros_like(x[:, :-1, :1])
    if remember:
        seen[:, 1:] = 1
    return net.observe(x[:, :-1], previous, h, seen)


def objective(net, rgb, actions, hist, joint, variant):
    b, k = actions.shape[:2]
    x = net.obs(rgb.flatten(0, 1)).view(b, k + 1, -1)
    c, z = split(x)
    displacement = shift(actions)
    anchor = robust(c[:, 1:] - c[:, :1] - displacement.cumsum(1))
    anchor = anchor + 0.45 * robust(c.diff(dim=1) - displacement)

    m = history(net, x, hist, actions, variant != "blind")
    start, goal, memory = x[:, 0], x[:, -1], m[:, 0]
    target = goal[:, None].expand(-1, k, -1)
    left = torch.arange(k, 0, -1, device=x.device, dtype=x.dtype)[None, :, None].expand(b, -1, 1)
    short, predicted = net.propose(x[:, :-1], target, m, left)
    remaining = displacement.flip(1).cumsum(1).flip(1)
    summed = robust((predicted - remaining) / left.sqrt())
    local = robust((short - actions) / 0.4, 0.35)
    observed = net.predict(x[:, :-1], m, actions)
    dx, dz = alignment(observed, x[:, 1:])
    one_step = dx + 0.5 * dz

    u, trajectory = [], []
    v, context = start, memory
    for i in range(k):
        action, _ = net.propose(v, goal, context, left[:, i])
        u.append(action)
        v, context = net.advance(v, context, actions[:, i])
        trajectory.append(v)
    track, forecast = alignment(torch.stack(trajectory, 1), x[:, 1:])
    inverse = robust((torch.stack(u, 1) - actions) / 0.4, 0.35)
    regularity = balanced(z)
    closed = forecast.new_zeros(())
    if joint:
        plan, end = net.path(start, goal, memory, k)
        reach, error = alignment(end, goal)
        closed = robust((plan.view_as(actions) - actions) / 0.4, 0.35)
        if variant != "actions":
            closed = closed + 0.5 * reach + 0.15 * error
    loss = 0.80 * anchor + inverse + 0.65 * local + 0.1 * regularity + joint * closed + 0.9 * summed
    if variant != "actions":
        loss = loss + 0.60 * track + 0.3 * forecast + 0.25 * one_step
    values = (loss, anchor, track, forecast, inverse, local, regularity, closed, summed, one_step)
    return loss, torch.stack(values).detach()
