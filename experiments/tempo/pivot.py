"""Open a gap behind the far end of an L using image feedback."""

from __future__ import annotations

import torch

from fiber.pro.model import point_command
from fiber.pro.search import error
from fiber.tempo.edge import axis, estimate
from fiber.tempo.sweep import tips


class Pivot:
    """Lightly pivot the near tip, circle around the other arm, then wedge underneath.

    Uses only the image-derived pose, outline and estimated command history.
    Coordinates are in rectified pixels with positive axes facing away from
    the walls. The underlying planner continues to run on every tick.
    """

    def __init__(self, count, device, *, pry=0.18, target=8.4, pressure=0.87, tries=3):
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.time = self.phase.clone()
        self.index = self.phase.clone()
        self.usage = self.phase.clone()
        self.age = self.phase.clone()
        self.wait = self.phase.clone()
        self.cool = self.phase.clone()
        self.pry = pry
        self.target = target
        self.pressure = pressure
        self.tries = tries

    def command(self, x, g, boxes, kernel, base, brake):
        lo, hi, sign = estimate(x, boxes)
        gap = lo.amin(1)
        pos = 108.7 + (x[:, :2] - 111.5) * sign
        dist, angle = error(x, g)
        far = ((dist > 17) | (angle > 0.62)) & ~brake
        (under, edge), (over, outer) = tips(x, boxes, sign)
        angle = x[:, 4:6].abs().amin(1)
        trapped = (gap.amax(1) < 10.8) & (angle < 0.19) & far
        # One arm must extend noticeably further in each direction.
        span = hi[:, 1] - hi[:, 0]
        bent = (span[:, 0] * span[:, 1] < 0) & (span.abs().amin(-1) > 8)
        self.wait = torch.where(trapped & bent, self.wait + 1, 0)
        start = (self.phase == 0) & (self.wait >= 1) & (self.usage < self.tries) & (self.cool == 0)
        # Choose an available gap first. Otherwise reserve the end with
        # more freedom for the initial pivot.
        need = under.flip(-1) < self.target
        point = (pos - over - 8.5).abs().maximum((pos.flip(-1) - outer).abs())
        room = under.flip(-1) + 0.78 * under * (edge.flip(-1) / edge.clamp_min(15)).clamp(0.6, 1.6)
        score = room + 0.16 * under - 0.02 * point + 14.0 * (~need).float()
        first = score.argmax(1)
        selected = torch.where(self.usage == 0, first, 1 - self.index)
        self.index = torch.where(start, selected, self.index)
        self.usage += start.long()
        self.phase = torch.where(start, 1, self.phase)
        self.age = torch.where(start, 0, self.age + 1)
        self.time = torch.where(start, 0, self.time + 1)
        i = self.index
        u, v = axis(pos, i), axis(pos.flip(1), i)
        wall = axis(under, i)
        opening = axis(under.flip(-1), i)
        upper = axis(outer, i)
        bound = axis(over, i) + 6.65
        reach = axis(hi.amax(1), i)
        shelf = axis(edge.flip(-1), i)
        near = (v - upper).abs() < 3.8
        outside = (v > upper + 6) & (u < bound - 2.0)
        at_tip = near & ((u - bound).abs() < 4.0)
        leave = (opening >= self.target) | (wall < 0.8)
        hit = (self.phase == 1) & at_tip
        self.phase = torch.where(hit, 2, self.phase)
        self.time = torch.where(hit, 0, self.time)
        around = ((self.phase == 1) | (self.phase == 2)) & (
            leave | ((self.phase == 2) & (self.time >= 3))
        )
        self.phase = torch.where(around, 3, self.phase)
        self.time = torch.where(around, 0, self.time)
        ready = (self.phase == 3) & (v < 8.3) & (u - shelf < 15.0) & (u > shelf + 2)
        self.phase = torch.where(ready, 4, self.phase)
        self.time = torch.where(ready, 0, self.time)
        left = torch.where(near, bound + 0.7, bound + 5.4)
        top = torch.where(outside, upper + 9.3, upper + 0.5)
        # Keep outside the bar until the fingertip is past its end.
        escape = (u - reach < 6.8) & (v > opening + 6.6)
        across = torch.where(escape, reach + 12.0, reach + 9.0)
        limit = axis(hi.flip(-1).gather(1, hi.argmax(1)[:, None]).squeeze(1), i)
        along = torch.where(escape, limit + 9.3, 6.3)
        go = torch.stack(
            (torch.where(self.phase == 1, left, across), torch.where(self.phase == 1, top, along)),
            1,
        )
        force = torch.stack(
            (
                torch.where(self.phase == 2, -self.pressure, -1.0),
                torch.where(self.phase == 2, (upper - v) * 0.06, -self.pry),
            ),
            1,
        )
        flip = i[:, None] == 1
        dest = 111.5 + (torch.where(flip, go.flip(1), go) - 108.7) * sign
        approach = point_command(x, dest, kernel)
        drag = torch.where(flip, force.flip(1), force) * sign
        move = torch.where((self.phase % 2 == 1)[:, None], approach, drag)
        end = (self.phase > 0) & (
            (gap.amax(1) > 14.2)
            | ~far
            | (self.age >= 23)
            | (angle > 0.42)
            | ((self.phase == 4) & (self.time >= 7))
        )
        self.cool = torch.where(end, 2, (self.cool - 1).clamp_min(0))
        self.phase = torch.where(end, 0, self.phase)
        use = self.phase > 0
        return torch.where(use[:, None], move.clamp(-1, 1), base), use
