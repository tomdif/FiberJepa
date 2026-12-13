"""Image-conditioned recovery when an outline is caught at two board edges.

The state consists of the measured pusher and block pose, a fitted outline
and the command history. All distances are in 224-pixel image coordinates.
No scene constants, corner labels or contact flags come from the simulator.
"""

from __future__ import annotations

import torch

from fiber.pro.model import point_command, rot
from fiber.pro.search import error


def estimate(x, boxes):
    """Enclose each oriented rectangle in a board-aligned box."""
    b, t = x[:, 2:4], x[:, 4:6]
    raw = boxes.unflatten(-1, (2, 4))
    c, w = raw[..., :2], raw[..., 2:]
    p = rot(c, t[:, None]) + b[:, None]
    half = w * t[:, None, :1].abs() + w.flip(-1) * t[:, None, 1:].abs()
    # Use distances from the nearest corner, with positive coordinates
    # always moving back into the workspace.
    sign = torch.where(b < 111.5, 1.0, -1.0)
    center = 108.7 + (p - 111.5) * sign[:, None]
    return center - half, center + half, sign


def options(lo, hi, p):
    """Four choices of face, two per rectangle, with an estimated free interval."""
    # For each push axis, work with the transverse interval on its far side.
    low, high = lo.flip(-1), hi.flip(-1)
    other = hi.flip(1)
    protrudes = other > hi - 1.0
    bound_low = torch.where(protrudes, high.flip(1) + 7.2, low)
    bound_high = torch.where(protrudes, low.flip(1) - 7.2, high)
    right = high - torch.maximum(low, bound_low)
    left = torch.minimum(high, bound_high) - low
    right = torch.where(protrudes, right, high - low)
    left = torch.where(protrudes, left, high - low)
    length = torch.maximum(left, right)
    end = torch.where(right > left, high, low + length)
    center = end - length * 0.64
    # Prefer long clear faces with support from the neighboring wall.
    reach = torch.maximum((hi + 7.0 - p[:, None]).abs(), (center - p.flip(-1)[:, None]).abs())
    score = 0.82 * length - 0.26 * reach - 0.45 * lo.clamp_min(0.0)
    return score.flatten(1), center.flatten(1), hi.flatten(1), length.flatten(1)


def choose(a, i):
    return a.gather(1, i[:, None]).squeeze(1)


def axis(a, i):
    return choose(a, i % 2)


class Edge:
    """A small finite-state recovery for prolonged contact at a corner."""

    def __init__(self, count, device, *, lateral=0.15, switch=False):
        z = torch.zeros(count, device=device, dtype=torch.long)
        self.clock = z
        self.cooldown = z.clone()
        self.index = z.clone()
        self.attempt = z.clone()
        self.pressing = z.bool()
        self.tight = z.clone()
        self.lateral = lateral
        self.switch = switch

    def command(self, x, g, boxes, kernel, base, brake):
        lo, hi, sign = estimate(x, boxes)
        gap = lo.amin(dim=1)
        p = 108.7 + (x[:, :2] - 111.5) * sign
        d, a = error(x, g)
        far = (d > 17.0) | (a > 0.62)
        aligned = x[:, 4:6].abs().amin(-1) < 0.21
        stuck = (gap.amax(-1) < 11.8) & aligned & far & ~brake
        self.tight = torch.where(stuck, self.tight + 1, 0)
        scores, center, boundary, length = options(lo, hi, p)
        if self.switch:
            gate = torch.arange(4, device=x.device)[None] % 2 == self.index[:, None] % 2
            scores = scores - 42.0 * (gate & (self.attempt[:, None] % 2 == 1))
        best = scores.argmax(1)
        start = (self.clock == 0) & (self.cooldown == 0) & (self.tight >= 3)
        start &= choose(length, best) > 5.0
        self.index = torch.where(start, best, self.index)
        self.attempt = self.attempt + start.long()
        self.clock = torch.where(start, 20, self.clock)
        active = self.clock > 0
        i = self.index
        normal = torch.nn.functional.one_hot(i % 2, 2).to(x.dtype)
        transverse = normal.flip(-1)
        touch = choose(boundary, i) + 6.7
        across = choose(center, i)
        away = axis(p, i) - touch
        off = axis(p.flip(-1), i) - across
        arrived = (away.abs() < 8.0) & (off.abs() < 4.1)
        self.pressing = active & (arrived | (self.pressing & ~start))
        # Come forward from outside the free face. Do not cut through a
        # neighboring part of a concave object to reach a recessed edge.
        before = torch.maximum(touch + 5.5, axis(hi.amax(1), i) + 9.2)
        stage = torch.where(off.abs() > 5.0, before, touch + 2.8)
        waypoint = normal * stage[:, None] + transverse * across[:, None]
        target = 111.5 + sign * (waypoint - 108.7)
        approach = point_command(x, target, kernel).clamp(-1.0, 1.0)
        rate = torch.where(self.attempt % 2 == 1, self.lateral, 0.29)
        sweep = sign * (-normal + rate[:, None] * transverse)
        cmd = torch.where(self.pressing[:, None], sweep, approach)
        detached = self.pressing & ((away > 12.0) | (away < -6.0))
        release = (gap.amax(-1) > 14.7) | (x[:, 4:6].abs().amin(-1) > 0.47)
        end = active & (detached | release | ~far | brake | (self.clock <= 1))
        self.clock = torch.where(end, 0, (self.clock - 1).clamp_min(0))
        self.cooldown = torch.where(end, 6, (self.cooldown - 1).clamp_min(0))
        used = active & ~end
        return torch.where(used[:, None], cmd, base), used
