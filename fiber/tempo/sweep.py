"""Image-based release of L shapes wedged at adjacent walls.

Estimate how much room is available behind each far tip. When neither
opening is large enough, push into a wall with a small tangential component,
watch the opening and reposition on the bar if needed.
"""

from __future__ import annotations

import torch

from fiber.pro.model import point_command, rot
from fiber.pro.search import error
from fiber.tempo.edge import axis, estimate


def tips(x, boxes, sign):
    """Identify the wall-side and inner corners at each of the two free ends."""
    pair = boxes.unflatten(-1, (2, 4))
    directions = x.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    offsets = pair[:, :, None, :2] + pair[:, :, None, 2:] * directions
    points = x[:, None, 2:4] + rot(offsets.flatten(1, 2), x[:, None, 4:6])
    local = 108.7 + (points - 111.5) * sign[:, None]

    def end(coef):
        other = local.flip(-1)
        where = (3 * other + coef * local).argmax(1, keepdim=True)
        return local.gather(1, where).squeeze(1), other.gather(1, where).squeeze(1)

    return end(-1), end(1)


def opposite(hi):
    """For each coordinate, transverse extent of the bar that extends furthest."""
    return hi.flip(-1).gather(1, hi.argmax(1)[:, None]).squeeze(1)


class Sweep:
    def __init__(
        self,
        count,
        device,
        *,
        speed=0.10,
        target=8.25,
        pry=0.26,
        pivot=0.0,
        prefer=0.0,
        span=37,
        fraction=0.25,
        width=10.8,
        end=4,
        slip=0.0,
        rhythm=1,
        free=14.2,
        direct=False,
        start_open=None,
        aim_bias=0.0,
        extra=0,
        patience=0,
    ):
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.index = self.phase.clone()
        self.pivoting = self.phase.bool()
        self.age = self.phase.clone()
        self.time = self.phase.clone()
        self.usage = self.phase.clone()
        self.cool = self.phase.clone()
        self.speed, self.target, self.pry = speed, target, pry
        self.pivot, self.prefer, self.span = pivot, prefer, span
        self.fraction, self.width, self.end = fraction, width, end
        self.slip, self.rhythm = slip, rhythm
        self.free, self.direct, self.start_open = free, direct, start_open
        self.aim_bias, self.extra = aim_bias, extra
        self.patience = patience
        self.high = self.phase.float()
        self.dry = self.phase.clone()
        self.tick = 0

    def command(self, x, g, boxes, kernel, base, brake):
        lo, hi, sign = estimate(x, boxes)
        gap = lo.amin(1)
        pos = 108.7 + (x[:, :2] - 111.5) * sign
        dist, angle = error(x, g)
        far = ((dist > 17) | (angle > 0.62)) & ~brake
        (under, edge), (over, outer) = tips(x, boxes, sign)
        angle = x[:, 4:6].abs().amin(1)
        span = hi[:, 1] - hi[:, 0]
        bent = (span[:, 0] * span[:, 1] < 0) & (span.abs().amin(-1) > 7)
        trapped = (gap.amax(1) < self.width) & (angle < 0.20) & far & bent
        if self.start_open and self.tick < self.start_open:
            trapped &= under.amax(1) < self.target - 0.30
        self.tick += 1
        start = (self.phase == 0) & trapped & (self.usage < 4) & (self.cool == 0)
        rim = opposite(hi)
        near = rim + 7.3
        length = edge - near
        point = (pos - over - 8.0).abs().maximum((pos.flip(-1) - outer).abs())
        room = under.flip(-1) + 0.74 * under * (edge.flip(-1) / edge.clamp_min(15)).clamp(0.6, 1.6)
        wide = under.flip(-1) >= self.target
        pin = (room >= self.pivot) & (self.pivot > 0) & (self.usage[:, None] == 0)
        # Prefer long uninterrupted faces. The second fitted rectangle can
        # make a longer lever than the face that sits perpendicular to it.
        score = (
            length
            - 0.40 * over
            + self.prefer * (span.flip(-1) > 0)
            + 1.4 * gap.flip(-1)
            - 0.06 * point
        )
        score = torch.where(pin, 120.0 + room + 0.2 * under, score)
        score = torch.where(wide, 170.0 + under.flip(-1) - 0.025 * point, score)
        first = score.argmax(1)
        pick = torch.where(self.usage == 0, first, 1 - self.index)
        self.index = torch.where(start, pick, self.index)
        self.pivoting = torch.where(start, axis(pin, pick), self.pivoting)
        self.usage += start.long()
        self.age = torch.where(start, 0, self.age + 1)
        self.time = torch.where(start, 0, self.time + 1)
        self.phase = torch.where(start, 1, self.phase)
        i = self.index
        u, v = axis(pos, i), axis(pos.flip(-1), i)
        wall = axis(under, i)
        opening = axis(under.flip(-1), i)
        upper = axis(outer, i)
        border = axis(over, i) + 6.65
        reach = axis(hi.amax(1), i)
        shelf = axis(edge.flip(-1), i)
        # Watch whether the tip rotates far enough to go round it.
        give_up = self.pivoting & ((wall < 0.8) | ((self.phase == 2) & (self.time >= 3)))
        self.pivoting &= ~give_up
        slip = ((v > upper + self.slip) | (u < border - 6) | give_up) & (self.phase == 2)
        self.phase = torch.where(slip, 1, self.phase)
        stage = axis(near + self.fraction * length, i)
        if self.aim_bias:
            stage = torch.lerp(stage, upper - 4.0, self.aim_bias)
        aim = torch.where(self.pivoting, upper + 0.4, stage)
        aligned = (v - aim).abs() < 3.2
        hit = (self.phase == 1) & aligned & ((u - border).abs() < 4.5)
        self.phase = torch.where(hit, 2, self.phase)
        self.time = torch.where(hit | slip, 0, self.time)
        around = ((self.phase == 1) | (self.phase == 2)) & (opening >= self.target)
        self.phase = torch.where(around, 3, self.phase)
        self.time = torch.where(around, 0, self.time)
        ready = (self.phase == 3) & (v < 8.0) & (u - shelf < 14.0) & (u > shelf + 1)
        self.phase = torch.where(ready, 4, self.phase)
        self.time = torch.where(ready, 0, self.time)
        # Move outside the bar before changing faces. The stage is
        # recomputed every tick using the new silhouette.
        outside = (u < border - 2.5) & (v > upper + 2.5)
        behind = (v < axis(rim, i) + 6.1) & (u > reach + 2.5)
        left = torch.where(aligned, border + 0.7, border + 5.8)
        left = torch.where(behind, reach + 9.6, left)
        top = torch.where(outside, upper + 9.3, aim)
        escape = (u - reach < 6.8) & (v > opening + 6.6)
        if self.direct:
            # Head towards the wall as the tip passes safely to the side.
            escape = escape & (u < reach - 6.0)
        across = torch.where(escape, reach + 12.0, reach + 8.6)
        along = torch.where(escape, axis(rim, i) + 9.5, 6.25)
        go = torch.stack(
            (torch.where(self.phase == 1, left, across), torch.where(self.phase == 1, top, along)),
            1,
        )
        rate = torch.minimum(
            (upper - v + self.slip + 1.5) * 0.052, torch.full_like(v, self.speed)
        ).clamp_min(0.0)
        # One firm press on the face, then slide. Optionally pulse rather
        # than keeping tangential speed high at every step.
        rate = torch.where((self.time % self.rhythm) == 0, rate, rate * 0.25)
        tangential = torch.where(self.pivoting, (upper - v) * 0.06, rate)
        force = torch.stack(
            (-torch.ones_like(u), torch.where(self.phase == 2, tangential, -self.pry)), 1
        )
        flip = i[:, None] == 1
        dest = 111.5 + (torch.where(flip, go.flip(1), go) - 108.7) * sign
        approach = point_command(x, dest, kernel)
        drag = torch.where(flip, force.flip(1), force) * sign
        move = torch.where((self.phase % 2 == 1)[:, None], approach, drag)
        timeout = self.age >= self.span
        if self.extra:
            abandon = opening < 0.72 * self.target
            if self.patience:
                progress = start | (opening > self.high + 0.32)
                self.high = torch.where(progress, opening, self.high)
                self.dry = torch.where(progress, 0, self.dry + 1)
                abandon = self.dry >= self.patience
            timeout &= ((self.phase < 3) & abandon) | (self.age >= self.span + self.extra)
        end = (self.phase > 0) & (
            (gap.amax(1) > self.free)
            | ~far
            | timeout
            | (angle > 0.42)
            | ((self.phase == 4) & (self.time >= self.end))
        )
        self.cool = torch.where(end, 2, (self.cool - 1).clamp_min(0))
        self.phase = torch.where(end, 0, self.phase)
        use = self.phase > 0
        return torch.where(use[:, None], move.clamp(-1, 1), base), use


class Release:
    """Use image-based corner recovery with a fixed entry schedule."""

    def __init__(self, base, rule, *, prefix=0, final=80):
        if not 0 <= prefix < final or final < 25:
            raise ValueError("Check the release budget")
        self.final = final
        self.base = base
        self.prefix = prefix
        self.new_rule = rule

    def __getattr__(self, k):
        return getattr(self.base, k)

    def reset(self, goal):
        self.base.reset(goal)
        self.rule = self.new_rule(self.n, self.device) if self.new_rule else None
        self.override = torch.zeros(self.n, device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def act(self, rgb):
        p = self.base
        clock = p.tick
        if clock >= self.final:
            raise RuntimeError("Corner episode finished")
        p.entry = 16 if clock < 16 else min(clock + 14, self.final - 9)
        u = p.act(rgb)
        if self.rule is not None and clock >= self.prefix:
            u, self.override = self.rule.command(
                p.xyz, p.goal, p.geometry[:, 2:10], p.model.kernel, u, p.braking
            )
            p.warm.masked_fill_(self.override[:, None, None, None], 0)
            p.u = u
        return u
