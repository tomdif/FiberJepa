"""Plan approaches in the object's frame, then compile bounded commands."""

import math

import torch

from fiber.pro.model import local
from fiber.pro.search import circle, cross, unit


def entry(line, direction, t, centers, radii):
    """Distance upstream along the stroke to an expanded visible rectangle."""
    rel = local(line, t)[:, :, None, :] - centers[:, None]
    d = local(direction, t)[:, :, None, :]
    inv = d.sign() / d.abs().clamp_min(1.0e-5)
    sides = rel * inv
    width = (radii[:, None] + 5.9) * inv.abs()
    lower = (sides - width).amax(-1)
    upper = (sides + width).amin(-1)
    first = torch.where(upper >= lower, upper, -100.0).amax(-1, keepdim=True)
    return torch.where(first > -90, first.clamp(-14.0, 44.0), torch.full_like(first, 21.0))


def timing(p, anchors, times, pace):
    """Spend the minimum per-axis travel time on each straight segment."""
    remain = times[:, None] * pace[..., None, :]
    pos = p[..., None, :]
    last = p
    for q in anchors:
        step = q - last
        length = step.abs().amax(-1, keepdim=True)[..., None, :].clamp_min(1.0e-5)
        pos = pos + (remain / length).clamp(0.0, 1.0) * step[..., None, :]
        remain = remain - length
        last = q
    return pos


def brush(search, x, g, r):
    b = x.shape[0]
    p = x[:, None, :2]
    o = x[:, None, 2:4]
    t = x[:, None, 4:6]
    delta = g[:, None, 2:4] - o
    bearing = torch.atan2(delta[..., 1:], delta[..., :1])
    distance = delta.norm(dim=-1, keepdim=True)
    rotation = local(g[:, None, 4:6], t)
    yaw = torch.atan2(rotation[..., 1:], rotation[..., :1])
    centers = search.m.offset.view(b, search.n, 2, 2)[:, 0]
    radii = search.m.radius.view(b, search.n, 2, 2)[:, 0]
    area = radii.prod(-1)
    rg2 = ((centers.square() + radii.square() / 3.0).sum(-1) * area).sum(1) / area.sum(1)

    def f(i):
        return r[..., i : i + 1]

    # A line passing slightly to one side turns the object as it translates.
    angle = bearing + (f(1) - 0.5) * torch.where(f(0) < 0.64, 0.92, 2 * math.pi)
    d = circle(angle)
    v = cross(d)
    target = (-yaw * rg2[:, None, None] / (distance + 12.0)).clamp(-17.0, 17.0)
    off = torch.where(f(3) < 0.62, target + (f(2) - 0.5) * 15.0, (f(2) - 0.5) * 48.0)
    upstream = entry(v * off, d, t, centers, radii)
    hit = (o + v * off - upstream * d).clamp(9.0, 214.0)
    direct = f(4) < 0.22
    # Avoid a long approach if a useful contact is already reachable.
    almost = ((p - hit).norm(dim=-1, keepdim=True) < 19.0) & (f(5) < 0.85)
    stage = (hit - (0.5 + 15.0 * f(5)) * d).clamp(9.0, 214.0)
    stage = torch.where(direct | almost, p, stage)
    short_side = ((p - o) * v).sum(-1, keepdim=True)
    side = torch.where(f(6) < 0.7, short_side.sign(), -short_side.sign())
    bypass = (o + v * side * (34.0 + 15.0 * f(8)) + d * (f(9) - 0.62) * 43.0).clamp(9.0, 214.0)
    bypass = torch.where(direct | almost | (f(7) < 0.55), p, bypass)
    length = distance * (0.55 + 0.65 * f(11)) + 7.0 + 14.0 * f(12)
    through = unit(o + v * off - p)
    direction = torch.where(direct, through, d)
    start = torch.where(direct, p, hit)
    start = torch.where(almost, p, start)
    length = torch.where(direct, length + (p - o).norm(dim=-1, keepdim=True), length)
    # A second segment can curve around a turning body.
    bend = (start + direction * length * 0.48).clamp(9.0, 214.0)
    aim = (
        start
        + direction * length
        + v * (f(13) - 0.5) * length * torch.where(f(3) < 0.5, 0.25, 1.25)
    ).clamp(9.0, 214.0)
    speed = torch.where(f(10) < 0.18, 7.0 + 42.0 * f(10), 15.3 + 3.4 * f(10))
    return timing(p, [bypass, stage, start, bend, aim], search.times, speed)


def sprint(search, x, g, r):
    p = x[:, None, :2]
    obj = x[:, None, 2:4]
    delta = g[:, None, 2:4] - obj
    bearing = torch.atan2(delta[..., 1:], delta[..., :1])
    dist = delta.norm(dim=-1, keepdim=True)

    def f(i):
        return r[..., i : i + 1]

    theta = bearing + (f(1) - 0.5) * torch.where(f(0) < 0.55, 1.09, 2 * math.pi)
    d, v = circle(theta), cross(circle(theta))
    rotation = local(g[:, None, 4:6], x[:, None, 4:6])
    yaw = torch.atan2(rotation[..., 1:], rotation[..., :1])
    lead = (-yaw * 225.0 / (dist + 16.0)).clamp(-12.0, 12.0)
    off = torch.where(f(3) < 0.45, lead + (f(2) - 0.5) * 20.0, (f(2) - 0.5) * 47.0)
    line = obj + v * off
    direct = f(4) < 0.29
    stage = (line - d * (26.0 + f(5) * 17.0)).clamp(9.0, 214.0)
    stage = torch.where(direct, p, stage)
    side = torch.where(f(6) < 0.5, 1.0, -1.0)
    mid = (obj + v * side * (37.0 + f(8) * 16.0) + d * (f(9) - 0.5) * 34.0).clamp(9.0, 214.0)
    mid = torch.where(direct | (f(7) < 0.62), p, mid)
    push = unit(line - stage)
    aim = (line + push * (dist * (0.4 + 0.81 * f(11)) + 6.0 + 13.0 * f(12))).clamp(9.0, 214.0)
    bend = torch.where(f(3) < 0.34, line + cross(push) * (f(13) - 0.5) * 19.0, line)
    speed = torch.where(f(10) < 0.2, 8.0 + 39.0 * f(10), 15.4 + 4.4 * f(10))
    if "max" in search.arm:
        speed = 17.2 + 3.5 * f(10)
    return timing(p, [mid, stage, bend, aim], search.times, speed)


def proposals(search, x, g, count):
    r = torch.rand(len(x), count, 14, device=x.device)
    points = sprint(search, x, g, r) if "sprint" in search.arm else brush(search, x, g, r)
    a = search.commands(x, points)
    torch.randn(len(x), count, 2, 7, device=x.device)
    return a
