"""Goal proposals from demonstrations and consequences from both routes.

Only demonstration commands are imitated. The simulated pairs train the
visual predictor, never label which trajectory to take at evaluation time.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.shared.model import D, shift, split

from .loss import alignment, balanced, history, robust

COLUMNS = (
    "total",
    "base",
    "fit",
    "motion",
    "flow",
    "appearance",
    "prediction",
    "pair_prediction",
    "separation",
    "order",
    "effect",
)
VARIANTS = ("paired", "absolute", "no_code")


def teach(net, x, h, a):
    """Preserve inverse and prediction training over all five remaining lengths."""
    b, k = a.shape[:2]
    c, z = split(x)
    s = shift(a)
    anch = robust(c[:, 1:] - c[:, :1] - s.cumsum(1)) + 0.45 * robust(c.diff(dim=1) - s)
    m = history(net, x, h, a, True)
    start, goal, memory = x[:, 0], x[:, -1], m[:, 0]
    target = goal[:, None].expand(-1, k, -1)
    left = torch.arange(k, 0, -1, device=x.device, dtype=x.dtype)[None, :, None].expand(b, -1, 1)
    local, rem = net.propose(x[:, :-1], target, m, left)
    summed = robust((rem - s.flip(1).cumsum(1).flip(1)) / left.sqrt())
    short = robust((local - a) / 0.4, 0.35)
    obs = net.predict(x[:, :-1], m, a)
    dx, dz = alignment(obs, x[:, 1:])
    u, traces = [], []
    v, context = start, memory
    for i in range(k):
        proposed, _ = net.propose(v, goal, context, left[:, i])
        u.append(proposed)
        v, context = net.advance(v, context, a[:, i])
        traces.append(v)
    estimate = torch.stack(traces, 1)
    track, forecast = alignment(estimate, x[:, 1:])
    inv = robust((torch.stack(u, 1) - a) / 0.4, 0.35)
    plan, end = net.path(start, goal, memory, k)
    reach, error = alignment(end, goal)
    closed = robust((plan.view_as(a) - a) / 0.4, 0.35)
    fit = 0.8 * anch + inv + 0.65 * short + 0.9 * summed + 0.1 * balanced(z) + 0.2 * closed
    motion = 0.6 * track + 0.25 * dx + 0.1 * reach
    code = 0.30 * forecast + 0.125 * dz + 0.03 * error
    flow = net.flow.objective(x[:, :-1], target, m, left, a)
    return fit, motion, code, flow, estimate


def relative(pred, target, floor):
    """Penalize getting a path's own outcome farther away than the other one."""
    target = target.detach()
    same = (pred - target).square().mean(-1)
    swap = (pred - target.flip(1)).square().mean(-1)
    span = target[:, 0] - target[:, 1]
    energy = span.square().mean(-1)
    offset = energy[:, None] * 0.4
    weight = (energy + floor)[:, None]
    margin = F.relu(same - swap + offset) / weight
    diff = pred[:, 0] - pred[:, 1] - span
    size = diff.square().mean(-1) / (energy + floor)
    return size.mean(), margin.mean()


def future(net, x, h, u, target):
    # Shape [N,2,5,133]. The same initial code and history are used on both paths.
    previous = net.observe(x[:, 0], x[:, 0], h, torch.zeros_like(x[:, 0, :1]))
    start = x[:, :1].expand(-1, 2, -1)
    initial = previous[:, None].expand(-1, 2, -1)
    forecast = net.rollout(start, initial, u)
    observed = x[:, 1:].reshape(len(x), 2, 5, -1)
    measured = target[:, 1:].reshape(len(x), 2, 5, -1)
    dx, dz = alignment(forecast, observed)
    expected = net.features(forecast)
    evidence = robust(expected - measured, 0.03)
    difference, order = relative(forecast[..., D:], observed[..., D:], 0.015)
    shape, preference = relative(expected, measured, 0.004)
    return dx, dz, evidence, difference, order, shape + preference


def objective(net, demos, paired, variant, strength):
    rgb, a, h = demos
    extra, u, last = paired
    b, k = rgb.shape[:2]
    inputs = torch.cat((rgb.flatten(0, 1), extra.flatten(0, 1)))
    features = net.obs.regions(inputs)
    z = net.obs(inputs, geometry=features)
    fitted = net.features(z)
    appearance = robust(fitted - features, 0.03)
    x = z[: b * k].view(b, k, -1)
    fit, motion, code, flow, estimate = teach(net, x, h, a)
    prediction = robust(net.features(estimate) - features[: b * k].view(b, k, -1)[:, 1:], 0.03)
    trajectories = z[b * k :].view(len(extra), -1, z.shape[-1])
    shape = features[b * k :].view(len(extra), -1, features.shape[-1])
    hide = torch.rand(len(extra), 1, 1, device=z.device) >= 0.5
    dx, dz, other, sep, order, effect = future(net, trajectories, last * hide, u, shape)
    base = (
        fit + motion + 0.24 * flow + 0.85 * appearance + 0.65 * prediction + 0.5 * dx + 0.8 * other
    )
    if variant != "no_code":
        base = base + code + 0.38 * dz
    total = base
    if variant != "absolute":
        total = total + strength * (0.045 * effect)
        if variant != "no_code":
            total = total + strength * (0.035 * sep + 0.04 * order)
    items = (total, base, fit, motion, flow, appearance, prediction, other, sep, order, effect)
    return total, torch.stack(items).detach()
