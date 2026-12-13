"""Test sustained contact, plausible arrival and conditional continuations."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.model import local, rot
from fiber.pro.policy import Packed
from fiber.pro.search import circle, cross, error, unit
from fiber.tempo.model import load

from .racing import Racing
from .search import lift, support, via


def pressure(search, x, g, r):
    """Travel with a rotating rim rather than starting a new push at each knot."""
    b = len(x)
    p, o, t = x[..., :2], x[..., 2:4], x[..., 4:6]
    k = search.m.kernel
    if search.method != "static":
        p = p + x[..., 6:8] @ (k[1] + k[2]) + x[..., 8:10] @ k[2]
    c = search.m.offset.view(b, search.n, 2, 2)[:, :1]
    w = search.m.radius.view(b, search.n, 2, 2)[:, :1]
    area = w.prod(-1)
    scale = (((c.square() + w.square() / 3).sum(-1) * area).sum(-1) / area.sum(-1))[..., None]
    offset = g[:, None, 2:4] - o
    length = offset.norm(dim=-1, keepdim=True)
    phase = local(g[:, None, 4:6], t)
    yaw = torch.atan2(phase[..., 1:], phase[..., :1])

    def f(i):
        return r[..., i : i + 1]

    yaw = torch.where((yaw.abs() > 2.45) & (f(8) < 0.22), yaw - yaw.sign() * 6.283185, yaw)
    bend = (f(0) - 0.5) * torch.where(f(1) < 0.6, 0.46, 1.8)
    # A continuous angular sweep about a shared contact, with varied slip.
    axis = unit(offset)
    side = cross(axis)
    direction = rot(axis, circle(bend))
    lever = (-yaw * scale / (length + 8.0)).clamp(-17.0, 17.0)
    lateral = lever + (f(2) - 0.5) * torch.where(f(3) < 0.7, 12.0, 31.0)
    arm = cross(direction) * lateral
    gap = support(arm, direction, t, c, w)
    touch = arm - gap * direction
    ready = (o + touch - direction * (f(4) * 7.0)).clamp(9.0, 214.0)
    ahead = ((p - o) * direction).sum(-1, keepdim=True)
    direct = ((ready - p).norm(dim=-1, keepdim=True) <= 18.0) | (f(5) < 0.14)
    favor = ((p - o) * side).sum(-1, keepdim=True).sign() * torch.where(f(6) < 0.72, 1.0, -1.0)
    lane = o + favor * (30.0 + f(7) * 15.0) * side + axis * ((f(8) - 0.45) * 32.0)
    lane = torch.where((ahead > 0.0) & ~direct, lane.clamp(9.0, 214.0), p)
    ready = torch.where(direct, p, ready)
    strength = torch.where(f(9) < 0.64, f(9) * 1.2, (f(9) - 0.65) * 0.29)
    anchors = [lane, ready]
    knots = (0.24, 0.58, 1.0)
    for s in knots:
        angle = yaw * (s + 2.1 * (f(10) - 0.5) * s * (1.0 - s))
        change = rot(touch, circle(angle))
        # Blend a material point with sliding to the next usable support.
        slip = axis * (2.0 + 10.0 * f(11)) * s
        passing = (f(13) - 0.5) * 22.0 * side * s
        line = touch + slip + passing
        pose = o + offset * s + bend * length * side * s * (1.0 - s)
        point = pose + torch.lerp(line, change, strength)
        anchors.append((point + (1.5 + 7.0 * f(12)) * axis).clamp(9.0, 214.0))
    return lift(p, anchors, [1.0] * len(anchors), search.times, search.steady)


def through(search, x, g, keep, states, new):
    """Branch from a predicted state into a new goal-conditioned *learned* plan."""
    b, n, h = states.shape[:3]
    amount = 96
    repeat = amount // n
    r = search.samples[:, :amount]
    moved = (states[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1) > 1.0
    start = torch.where(moved.any(-1), moved.int().argmax(-1) + 1, 1).repeat(1, repeat)
    width = (search.left.clamp(1.0, h) - start).clamp_min(1.0)
    hit = (start + (r[..., 12] - 0.24) * width).long().clamp(1, h - 1)
    if "fork" in search.options:
        hit = (start + torch.floor(3.0 * r[..., 12]) - 1.0).long().clamp(1, h - 1)
    state = (
        states.repeat(1, repeat, 1, 1)
        .gather(2, (hit - 1)[..., None, None].expand(-1, -1, 1, 15))
        .squeeze(2)
    )
    j = 48 if "halfway" in search.options else 72
    noise = torch.erfinv((2 * search.samples - 1).clamp(-0.999999, 0.999999)) * (-1.41421356)
    actions = search.flow.sample(
        state[:, :j].reshape(b * j, -1),
        g[:, None].expand(-1, j, -1).reshape(b * j, -1),
        search.boxes(b)[:, None].expand(-1, j, -1).reshape(b * j, -1),
        noise.reshape(b, 72, 1, 28)[:, :j].reshape(b * j, 1, 28),
        n=5,
    ).reshape(b, j, h, 2)
    actions = (actions * 1.23).clamp(-1.0, 1.0)
    more = via(search, state, g, r)
    future = torch.cat([actions, more[:, j:]], 1)
    t = torch.arange(h, device=x.device) - hit[..., None]
    suffix = future.gather(2, t.clamp_min(0)[..., None].expand(-1, -1, -1, 2))
    child = torch.where(t[..., None] < 0, keep.repeat(1, repeat, 1, 1), suffix)
    return torch.cat([new[:, :-amount], child], 1)


def safety(search, y):
    """Penalize a rim simultaneously pinned near two adjacent board edges."""
    b, n, h = y.shape[:3]
    centers = search.m.offset.view(b, n, 1, 2, 2)
    size = search.m.radius.view(b, n, 1, 2, 2)
    orient = y[..., None, 4:6]
    extent = rot(centers, orient) + y[..., None, 2:4] - 111.5
    radius = size * orient[..., :1].abs() + size.flip(-1) * orient[..., 1:].abs()
    support = (extent.abs() + radius).amax(-2)
    close = ((support - 92.0) / 14.0).clamp(0.0, 1.0)
    cost = close.prod(-1) + close.sum(-1) * 0.06
    return cost.mean(2) + 0.45 * cost.amax(2)


def chance(search, x, y, goal):
    """Short-horizon entry under a simple, depth-dependent uncertainty band."""
    d, a = error(y, goal[:, None, None])
    t = search.times
    # Uncertainty starts at contact. A gap-free approach can be long.
    moving = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
    contact = moving > 0.6
    turns = contact.float().cumsum(-1)
    fuzz = (0.65 + 0.57 * turns + 0.1 * t).clamp_max(7.0)
    reach = torch.sigmoid((8.6 - d) / fuzz)
    turn = torch.sigmoid((0.346 - a) * 27.0 / fuzz)
    win = (reach * turn * (t <= search.left)).amax(-1)
    return 1.0 - win


def transit(search, x, y, goal):
    """Measure remaining push time using maximum displacement on either axis."""
    d, a = error(y, goal[:, None, None])
    moving = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
    contact = (moving > 0.75).float()
    remain = goal[:, None, None, 2:4] - y[..., 2:4]
    straight = (remain.abs().amax(-1) - 7.5).clamp_min(0)
    rotate = (a - 0.32).clamp_min(0)
    spent = torch.minimum(search.times, search.left.clamp_min(1))
    duration = straight / 17.0 + 0.54 * rotate + 0.24 * (1.0 - contact)
    shortage = (duration + spent - search.left.clamp_min(1)).clamp_min(0)
    ok = (d < 8.3) & (a < 0.33)
    waiting = ok.float().cumsum(-1) < 1
    # No preference after predicted docking or after the deadline.
    on = (search.times <= search.left) & waiting
    score = duration + 1.25 * shortage
    return (score * on).sum(-1) / (search.times <= search.left).float().sum().clamp_min(1)


class Drive(Racing):
    def __init__(self, model, options, method, seed):
        super().__init__(model, options, method, seed)
        if "twin" in options:
            self.coach = load(f"models/school/tempo_inverse_{seed}.pt", self.device)
        if "average" in options:
            self.first = self.critic
            self.second = load(f"models/school/tempo_time_{seed}.pt", self.device)
            self.critic = lambda z: 0.5 * (self.first(z) + self.second(z))

    def approach(self, x, g, count):
        a = super().approach(x, g, count)
        if "drive" in self.options:
            b = pressure(self, x[:, None], g, self.samples)
            a = torch.cat((a[:, :48], b[:, 48:96], a[:, 96:]), 1)
        if "twin" in self.options:
            z = torch.erfinv((2 * self.samples - 1).clamp(-0.999999, 0.999999)) * (-1.41421356)
            v = z.reshape(len(x), 72, 28)[:, :48]
            b = self.coach.sample(x, g, self.boxes(len(x)), v, n=7)
            a = torch.cat([a[:, :48], (1.15 * b).clamp(-1.0, 1.0), a[:, 96:]], 1)
        return a

    def split(self, x, g, keep, states, new):
        if "through" in self.options:
            return through(self, x, g, keep, states, new)
        return super().split(x, g, keep, states, new)

    def cost(self, x, g, a, scale):
        raw = super().cost(x, g, a, scale)
        y = self.predicted.view(len(x), self.n, self.h, -1)
        if "clear" in self.options:
            weight = 80.0 if "widewall" in self.options else 27.0
            raw = raw + weight * safety(self, y)
        if "safe" in self.options:
            raw = raw + (65.0 if "high" in self.options else 26.0) * chance(self, x, y, g)
        if "coastline" in self.options:
            raw = raw + (14.0 if "high" in self.options else 4.8) * transit(self, x, y, g)
        return raw


@torch.no_grad()
def drive(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Drive(policy.model, options, method, seed)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
