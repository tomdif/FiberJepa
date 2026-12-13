"""Plan a small sliding contact followed by rotation away from a wall."""

from __future__ import annotations

import torch

from fiber.pro.model import point_command
from fiber.pro.search import error

from .edge import axis, choose, estimate, options


class Ratchet:
    """Use a corner as support when a second edge blocks ordinary pushing.

    The controller works in a local frame pointing inwards from the corner.
    It never reads a collision event. A change of phase depends on the
    silhouette and on how long the pusher has been working on a face.
    """

    def __init__(
        self,
        count,
        device,
        *,
        rate=0.11,
        target=0.33,
        limit=15,
        width=7.0,
        push=0.72,
        warmup=6,
        flip=False,
        feedback=0.0,
        bias=0.0,
        repeat=False,
        duration=39,
        slip=4.0,
        stop_gap=15.9,
        tight=11.8,
        latest=100,
    ):
        z = torch.zeros(count, device=device, dtype=torch.long)
        self.clock = z
        self.cooldown = z.clone()
        self.index = z.clone()
        self.attempt = z.clone()
        self.phase = z.clone()
        self.since = z.clone()
        self.wait = z.clone()
        self.rate, self.target, self.limit = rate, target, limit
        self.width, self.push, self.warmup = width, push, warmup
        self.flip = flip
        self.tight, self.latest = tight, latest
        self.tick = 0
        self.duration, self.slip, self.stop_gap = duration, slip, stop_gap
        self.feedback, self.bias, self.repeat = feedback, bias, repeat

    def command(self, x, g, boxes, kernel, base, brake):
        lo, hi, sign = estimate(x, boxes)
        gap = lo.amin(dim=1)
        p = 108.7 + (x[:, :2] - 111.5) * sign
        d, a = error(x, g)
        far = ((d > 17.0) | (a > 0.62)) & ~brake
        angle = x[:, 4:6].abs().amin(-1)
        self.tick += 1
        stuck = (gap.amax(-1) < self.tight) & (angle < 0.21) & far & (self.tick <= self.latest)
        self.wait = torch.where(stuck, self.wait + 1, 0)
        _, mid, face, span = options(lo, hi, p)
        start = (self.clock == 0) & (self.cooldown == 0) & (self.wait >= 2)
        # Choose a face recessed between the other bar and the wall. A
        # long neighboring bar gives us a lever after sliding has begun.
        free = hi.flip(-1).flatten(1)
        score = (hi.flip(1) - hi).flatten(1) - 0.36 * lo.flatten(1)
        score = torch.where(span > 6.8, score, -1000.0)
        first = score.argmax(1)
        same = torch.arange(4, device=x.device)[None] % 2 == first[:, None] % 2
        backup = torch.where(same, -2000.0, score).argmax(1)
        reverse = (self.attempt.remainder(2) == 1) ^ self.flip
        pick = torch.where(reverse, backup, first)
        self.index = torch.where(start, pick, self.index)
        self.attempt += start.long()
        self.clock = torch.where(start, self.duration, self.clock)
        self.since = torch.where(start, 0, self.since + 1)
        self.phase = torch.where(start, 0, self.phase)
        active = self.clock > 0
        i = self.index
        e = torch.tensor([1.0, 0.0], device=x.device)
        along = torch.where((i % 2 == 0)[:, None], e, e.flip(0))
        side = along.flip(-1)
        u, v = axis(p, i), axis(p.flip(-1), i)
        bound = choose(face, i)
        stop = bound + 6.64
        edge = choose(free, i)
        cross = choose(mid, i) + (self.target - 0.36) * choose(span, i)
        ready = (u - stop).abs() < 4.4
        enter = (self.phase == 0) & ready & ((v - cross).abs() < 3.0)
        self.phase += enter.long()
        self.since = torch.where(enter, 0, self.since)
        # When coming from a wall, clear the outside end first.
        around = (u < stop - 2.0) & (v > edge + 2.0)
        dest = torch.where(around, edge + 8.6, cross)
        lane = torch.where((v - cross).abs() > 3.0, stop + 5.0, stop + 1.0)
        waypoint = along * lane[:, None] + side * dest[:, None]
        bound_rate = self.feedback * (edge - v + self.bias)
        speed = torch.where(
            torch.as_tensor(self.feedback, device=x.device) == 0.0,
            self.rate,
            torch.minimum(bound_rate, torch.as_tensor(self.rate, device=x.device)).clamp_min(-0.36),
        )
        sweep = -along + speed[:, None] * side
        partial = axis(gap.flip(-1), i) > self.width
        done = (v > edge + self.slip) | (u < stop - 6.0)
        second = (self.phase == 1) & (partial | done | (self.since >= self.limit))
        again = second & ~partial & self.repeat
        self.phase = torch.where(again, 0, self.phase + second.long())
        self.since = torch.where(second, 0, self.since)
        # Visit the end of the adjacent bar, then push down toward the
        # corner with a small component pressing against the other wall.
        cap = axis(hi.amax(1), i)
        rim = choose(free, torch.bitwise_xor(i, 2))
        outside = torch.where(u > cap + 5.9, 6.45, rim + 9.2)
        lane = torch.maximum(u.clamp_max(100.0), cap + 9.1)
        lane = torch.where(v > rim + 9.0, cap + 9.2, lane)
        rimpoint = along * lane[:, None] + side * outside[:, None]
        tip = (v < 8.0) & ((u - cap - 6.7).abs() < 5.0)
        turn = (self.phase == 2) & tip
        self.phase += turn.long()
        self.since = torch.where(turn, 0, self.since)
        lateral = torch.where(self.since < self.warmup, self.push, 0.09)
        curved = -along - lateral[:, None] * side
        path = torch.where((self.phase >= 2)[:, None], rimpoint, waypoint)
        toward = 111.5 + (path - 108.7) * sign
        approach = point_command(x, toward, kernel).clamp(-1.0, 1.0)
        drag = sign * torch.where((self.phase == 3)[:, None], curved, sweep)
        action = torch.where((self.phase % 2 == 0)[:, None], approach, drag)
        release = (gap.amax(-1) > self.stop_gap) | (angle > 0.48)
        end = active & (
            release | ~far | (self.clock <= 1) | ((self.phase == 3) & (self.since > 12))
        )
        self.clock = torch.where(end, 0, (self.clock - 1).clamp_min(0))
        self.cooldown = torch.where(end, 2, (self.cooldown - 1).clamp_min(0))
        use = active & ~end
        return torch.where(use[:, None], action, base), use
