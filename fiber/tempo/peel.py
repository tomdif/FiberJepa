"""Visual recovery by moving onto a free end of a wall-adjacent bar."""

from __future__ import annotations

import torch

from fiber.pro.model import point_command
from fiber.pro.search import error

from .edge import axis, choose, estimate, options


class Peel:
    """Alternate a slide on a free face and an approach from the outer end."""

    def __init__(self, count, device, strategy="peel"):
        self.strategy = strategy
        z = torch.zeros(count, device=device, dtype=torch.long)
        self.clock = z
        self.index = z.clone()
        self.phase = z.clone()
        self.since = z.clone()
        self.idle = z.clone()
        self.attempt = z.clone()
        self.hold = z.clone()

    def command(self, x, g, boxes, kernel, base, brake):
        lo, hi, sign = estimate(x, boxes)
        gap = lo.amin(dim=1)
        p = 108.7 + (x[:, :2] - 111.5) * sign
        d, a = error(x, g)
        far = ((d > 17.0) | (a > 0.62)) & ~brake
        rotation = x[:, 4:6].abs().amin(-1)
        tight = (gap.amax(-1) < 12.0) & (rotation < 0.22) & far
        self.idle = torch.where(tight, self.idle + 1, 0)
        scores, across, border, width = options(lo, hi, p)
        # Push on the shorter accessible face. This can drag the bar along
        # a wall toward the free space on the opposite side.
        arm = hi.flip(1) - hi
        depth = ((hi - lo) - (hi - lo).flip(-1)).flatten(1)
        scores = scores - 0.42 * depth + 0.24 * arm.flatten(1)
        scores = scores - torch.where(width < 4.5, 1000.0, 0.0)
        axis_id = gap.argmax(-1)
        swept = self.attempt % 2 == 1
        wide = gap.amax(-1) > (3.65 if self.strategy == "tip" else 5.5)
        try_tip = wide | swept
        # Choose the bar near that wall. Its end lies farthest from the
        # perpendicular wall while remaining adjacent to the first one.
        face = (hi.flip(-1) - lo * 1.5).flatten(1)
        slots = torch.arange(4, device=x.device)[None] % 2
        face = face - 1000.0 * (slots != axis_id[:, None])
        best = torch.where(try_tip, face.argmax(1), scores.argmax(1))
        start = (self.clock == 0) & (self.hold == 0) & (self.idle >= 2)
        self.index = torch.where(start, best, self.index)
        self.attempt += start.long()
        how = torch.where(try_tip, 2, 0)
        self.phase = torch.where(start, how, self.phase)
        self.clock = torch.where(start, 22, self.clock)
        self.since = torch.where(start, 0, self.since + 1)
        active = self.clock > 0
        i = self.index
        horizontal = torch.tensor([1.0, 0.0], device=x.device)
        along = torch.where((i % 2 == 0)[:, None], horizontal, horizontal.flip(-1))
        side = along.flip(-1)
        px, py = axis(p, i), axis(p.flip(-1), i)
        target = choose(border, i) + 6.7
        y = choose(across, i)
        farthest = axis(hi.amax(1), i)
        pullback = torch.maximum(target + 5.5, farthest + 9.0)
        stage = torch.where((py - y).abs() > 5.0, pullback, target + 2.8)
        warm = along * stage[:, None] + side * y[:, None]
        # Approach the tip from beyond its free end. The pusher can move
        # toward the wall once it has cleared the end of the bar.
        cap = choose(hi.flip(-1).flatten(1), i)
        end = choose(border, i)
        rim = torch.maximum(end + 10.0, torch.full_like(end, 12.0))
        aim_u = torch.where(py < cap + 6.0, rim, 6.4)
        aim_v = cap + 9.5
        outer = along * aim_u[:, None] + side * aim_v[:, None]
        ready = ((px - target).abs() < 7.0) & ((py - y).abs() < 4.1)
        tip = (px < 8.4) & ((py - (cap + 6.7)).abs() < 6.5)
        enter = ((self.phase == 0) & ready) | ((self.phase == 2) & tip)
        self.phase = self.phase + enter.long()
        self.since = torch.where(enter, 0, self.since)
        outside = self.phase >= 2
        chasing = 111.5 + sign * (torch.where(outside[:, None], outer, warm) - 108.7)
        approach = point_command(x, chasing, kernel).clamp(-1.0, 1.0)
        slow = 0.12 if self.strategy == "peel" else 0.18
        lateral = torch.where(self.since < 4, slow + 0.08, slow)
        slide = sign * (-along + lateral[:, None] * side)
        toward = torch.where(self.since < 5, 0.69, 0.15)
        fold = sign * (-toward[:, None] * along - side)
        effort = torch.where(outside[:, None], fold, slide)
        cmd = torch.where((self.phase % 2 == 1)[:, None], effort, approach)
        # Give the general planner control once it can reach behind the
        # piece. If sliding opened only a narrow gap, try the tip next.
        partial = (self.phase == 1) & (self.since > 5) & (gap.amax(-1) > 6.4)
        apart = (self.phase == 1) & ((px - target > 12.0) | (px - target < -10.0))
        freed = (gap.amax(-1) > 15.8) | (rotation > 0.54)
        end = active & (freed | ~far | (self.clock == 1) | partial | apart)
        self.hold = torch.where(end, torch.where(partial, 0, 3), (self.hold - 1).clamp_min(0))
        self.clock = torch.where(end, 0, (self.clock - 1).clamp_min(0))
        use = active & (~end | partial)
        return torch.where(use[:, None], cmd, base), use
