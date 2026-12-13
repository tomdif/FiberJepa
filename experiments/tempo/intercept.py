"""Try to combine approach, rotation and translation from the first contact.

This is a proposal heuristic based on the two measured rectangles. No physics
engine is involved. Every selected sequence is scored by Tempo's learned rollout
against the original goal. Durations are computed for the measured actuator.
"""

from __future__ import annotations

import torch

from fiber.pro.model import local, rot
from fiber.pro.search import circle, cross, error, unit
from fiber.tempo.routes import lift
from fiber.tempo.search import TempoSearch


def nearer(x, g):
    """Aim inside the near edge of the success region only while constructing proposals."""
    d = g[..., 2:4] - x[..., 2:4]
    a = local(g[..., 4:6], x[..., 4:6])
    turn = torch.atan2(a[..., 1:2], a[..., :1])
    # Close along the longer table dimension when this saves a tick.
    size = d.abs().amax(-1, keepdim=True)
    weighted = unit(d * (d.abs() / size.clamp_min(1)).square())
    shift = weighted * torch.minimum(0.28 * size, torch.full_like(size, 6.2))
    spin = (turn * 0.27).clamp(-0.235, 0.235)
    return torch.cat([g[..., :2], g[..., 2:4] - shift, rot(g[..., 4:6], circle(-spin))], -1)


def strikes(search, x, g, r, number):
    """Choose a reachable face that begins useful rotation on the way to the goal."""
    b = x.shape[0]
    c = search.m.offset.view(b, search.n, 2, 2)[:, :1]
    w = search.m.radius.view(b, search.n, 2, 2)[:, :1]
    geom = torch.cat([c, w], -1)
    k = search.m.kernel
    p = x[:, None, :2] + x[:, None, 6:8] @ (k[1] + k[2]) + x[:, None, 8:10] @ k[2]
    o = x[:, None, 2:4]
    t = x[:, None, 4:6]
    target = g[:, None, 2:4]
    delta = target - o
    phase = local(g[:, None, 4:6], t)
    turn = torch.atan2(phase[..., 1:2], phase[..., :1])
    direction = unit(delta)
    length = delta.norm(dim=-1, keepdim=True)
    a = w.prod(-1)
    moment = ((c.square() + w.square() / 3).sum(-1) * a).sum(-1, keepdim=True) / a.sum(
        -1, keepdim=True
    )
    # Compare four geometric routes per slot. These operations choose
    # initial control points and do not evaluate any dynamics forecasts.
    r = torch.cat([r[:, :number].roll(shifts=i, dims=-1) for i in (0, 3, 7, 11)], dim=1)

    def f(i):
        return r[..., i : i + 1]

    def travel(v):
        return (v @ search.steady).abs().amax(-1, keepdim=True)

    chosen = torch.where(f(0) < 0.5, geom[..., 0, :], geom[..., 1, :])
    body = chosen[..., :2]
    radius = chosen[..., 2:4]
    swap = f(1) < 0.5
    which = torch.where(f(2) < 0.5, -1.0, 1.0)
    normal = torch.cat([swap * which, (~swap) * which], -1)
    tangent = cross(normal)
    slide = (f(3) * 2 - 1) * 1.18
    rim = body + (normal + slide.clamp(-1, 1) * tangent) * radius
    # Include glancing corner hits, even when starting on the far side.
    bend = (slide - slide.clamp(-1, 1)) * 5.5
    surface = rot(normal, circle(bend))
    touch = rim + surface * 6.58
    hidden = ((touch[..., None, :] - c).abs() - w).clamp_min(0).norm(dim=-1).amin(-1, keepdim=True)
    rel = rot(touch, t)
    point = o + rel
    inward = -rot(surface, t)
    slip = (direction * cross(inward)).sum(-1, keepdim=True)
    force = unit(inward + cross(inward) * (0.29 * slip + (f(4) - 0.5) * 0.36).clamp(-0.3, 0.3))
    lever = (cross(rel) * force).sum(-1, keepdim=True)
    # Rotate a little way before asking the pusher to travel straight.
    need = turn * moment / (lever.sign() * lever.abs().clamp_min(3.0) + 1.0e-4)
    reach = torch.minimum(0.70 * length + 12, torch.full_like(length, 57.0))
    run = torch.minimum((need * (0.45 + 0.6 * f(5))).clamp_min(5), reach)
    run = torch.where(f(6) < 0.22, reach * (0.18 + 0.8 * f(5)), run)
    yaw = (run * lever / moment).clamp(-1.9, 1.9)

    # Two points follow the same rotating material point on the perimeter.
    def arc(frac):
        angle = yaw * frac
        translation = rot(force, circle(angle * 0.5)) * run * frac
        return o + translation, rot(rel, circle(angle))

    mid, mrel = arc(0.48)
    next_center, nrel = arc(1.0)
    drive = target - next_center
    keep = unit(drive)
    final_carrier = rot(nrel, circle((turn - yaw).clamp(-1.2, 1.2)))
    exit_point = target + torch.lerp(nrel, final_carrier, f(7)) + (9 + f(8) * 17) * keep
    to_contact = point - p
    # A small approach bevel lets the hand arrive already moving inwards.
    far = travel(to_contact) > 1.2
    divert = point - inward * (f(9) * 13.0)
    start = torch.where(far & (f(10) < 0.4), divert, point)
    # Prefer an exposed edge, a short path and compatible facing on impact.
    near = (rot(force, circle(yaw)) * keep).sum(-1, keepdim=True)
    forward = (unit(to_contact) * inward).sum(-1, keepdim=True)
    swing = (turn - yaw).abs()
    wall = ((point - 111.5).abs().amax(-1, keepdim=True) - 101.5).clamp_min(0)
    time = travel(start - p) + travel(point - start) + travel(mid + mrel - point)
    time = time + travel(next_center + nrel - mid - mrel) + travel(drive)
    penalty = 0.98 * swing + 1.35 * (0.7 - near).clamp_min(0)
    penalty = penalty + 2.5 * (0.12 - forward).clamp_min(0) * far.float()
    value = time + penalty + 0.32 * wall + 4 * (6.5 - hidden).clamp_min(0) + 0.50 * f(11)
    i = value.view(b, 4, number).argmin(1) * number + torch.arange(number, device=x.device)[None]

    def select(v):
        return v.gather(1, i[..., None].expand(-1, -1, 2)).clamp(9, 214)

    anchors = [select(v) for v in (start, point, mid + mrel, next_center + nrel, exit_point)]
    return lift(p, anchors, [1.0] * 5, search.times, search.steady)


class Intercept(TempoSearch):
    def __init__(self, original, mode):
        super().__init__(original.m, original.flow, original.critic)
        self.mode = mode

    def approach(self, x, g, count):
        near = nearer(x, g)
        target = near if self.mode in ("near", "together") else g
        original = super().approach(x, target, count)
        if self.mode == "near":
            return original
        number = 72 if self.mode == "strike" else 40
        u = strikes(self, x, near if self.mode == "together" else g, self.samples, number)
        actions = torch.cat([original[:, :-number], u], 1)
        # For nearby goals retain the original short-range commands.
        d, a = error(x, g)
        use = (d > 40) | (a > 1.10)
        return torch.where(use[:, None, None, None], actions, original)
