"""Receding-horizon controller for a known inventory of silhouettes.

Observations are current and goal RGB. The controller receives no grade.
For a rotationally symmetric shape it can visit more than one visually
equivalent orientation, with every attempt charged to the same budget.
"""

from __future__ import annotations

import numpy as np
import torch

from fiber.pro.model import local, rot

from .model import load, unit
from .vision import CENTERED, COM, ORDER, Track


def perpendicular(v):
    return torch.stack([-v[..., 1], v[..., 0]], -1)


def angle(v):
    return torch.atan2(v[..., 1], v[..., 0])


def trigonometry(x):
    return torch.stack([x.cos(), x.sin()], -1)


def distance(x, g, origin):
    offset = rot(origin, x[..., 4:6]) - rot(origin, g[..., 4:6])
    position = ((x[..., 2:4] - g[..., 2:4]) - offset).norm(dim=-1)
    turn = angle(local(g[..., 4:6], x[..., 4:6])).abs()
    fingertip = (x[..., :2] - g[..., :2]).norm(dim=-1)
    return position, turn, fingertip


def pick(z, indices):
    return z.gather(1, indices[..., None, None].expand(*indices.shape, z.shape[2], z.shape[3]))


def anchors(start, via, end, t1, t2, curve, h):
    """Desired positions. Two paths can differ before their common endpoint."""
    first = (h / t1[..., None].clamp_min(0.05)).clamp(0.0, 1.0)
    second = ((h - t1[..., None]) / (t2 - t1)[..., None].clamp_min(0.05)).clamp(0.0, 1.0)
    return (
        start[..., None, :]
        + (via - start)[..., None, :] * first[..., None]
        + (end - via)[..., None, :] * second[..., None]
        + curve[..., None, :] * (4 * first * (1 - first))[..., None]
    )


def inverse(points, x, response):
    """Invert the full pusher path under a learned two-state response.

    Unconstrained controls reproduce every point. Saturated commands
    are projected and the remaining distance carried to later controls.
    """
    start = x[..., :2]
    velocity = x[..., 6:8]
    cmd = []
    for j in range(points.shape[-2]):
        u = (((points[..., j, :] - start) - response[1, 0] * velocity) / response[0, 0]).clamp(
            -100, 100
        )
        start = start + response[0, 0] * u + response[1, 0] * velocity
        velocity = response[0, 1] * u + response[1, 1] * velocity
        cmd.append(u / 100)
    return torch.stack(cmd, -2)


class Search:
    h = 10
    keep = 12
    n = 192

    def __init__(self, model):
        self.model = model
        self.device = model.response.device
        self.t = torch.arange(1, self.h + 1, device=self.device, dtype=torch.float32)
        self.index = torch.arange(self.n, device=self.device)[None]
        self.rate = torch.linspace(
            0.09, 0.39, self.n // self.keep, device=self.device
        ).repeat_interleave(self.keep)
        self.rate[: self.keep] = 0.0

    def fresh(self, x, g, boxes, tick):
        b = len(x)
        t = self.t
        r = torch.rand(b, self.n, 10, device=self.device)
        p = x[:, None, :2]
        c = x[:, None, 2:4]
        phase = x[:, None, 4:6]
        goal = g[:, None, 2:4]
        delta = goal - c
        reach = g[:, None, :2]
        spin = angle(local(g[:, None, 4:6], phase))
        direction = unit(torch.where((delta.abs().sum(-1) < 2)[..., None], c - p, delta))
        bias = perpendicular(direction)
        # Some plans start near the current contact. Others head for the
        # far side of the object with a lever arm for the requested turn.
        rad = r[:, :, 0] * 2 - 1
        use = self.index % 5
        yaw = rad * torch.where(use < 2, 0.35, torch.where(use < 4, 1.45, 3.14))
        a = rot(direction, trigonometry(yaw))
        a = torch.where((use == 3)[..., None], rot(unit(c - p), trigonometry(rad * 0.87)), a)
        rel = local(a, phase)
        projection = (
            boxes[:, None, :, 2:] * rel[..., None, :].abs()
            - boxes[:, None, :, :2] * rel[..., None, :]
        ).sum(-1).amax(-1) + 15
        length = projection + (r[:, :, 1] - 0.5) * 26
        leverage = (2 * r[:, :, 2] - 1) * 41 - spin.sign() * torch.clamp(spin.abs() * 19, 0, 19)
        aim = c - length[..., None] * a + leverage[..., None] * perpendicular(a)
        # Include strokes in place and offsets that rotate about the center.
        shift = delta.norm(dim=-1)
        travel = (shift + 28 * spin.abs() + 15) * (0.55 + r[:, :, 3])
        end = aim + a * travel[..., None] + perpendicular(a) * (r[:, :, 4:5] - 0.5) * 50
        y = (aim - p).abs().amax(-1)
        t1 = torch.ceil((y + 8) / (20 + r[:, :, 5] * 22)).clamp_min(1)
        t2 = t1 + torch.ceil(travel / (17 + r[:, :, 6] * 23)).clamp_min(1)
        curve = perpendicular(unit(aim - p)) * (
            (r[:, :, 7:8] - 0.5) * torch.minimum(y, torch.full_like(y, 175))[..., None]
        )
        arc = anchors(p, aim, end, t1, t2, curve, t)

        # Try direct, bowed and two-leg transfers to the fingertip goal.
        left = 5 - tick.remainder(5)
        goal_time = torch.where(use < 3, left, left + 5)
        lift = perpendicular(unit(reach - p)) * (r[:, :, 8:9] - 0.5) * 240
        lift = torch.where((self.index < 4)[..., None], 0.0, lift)
        via = (p + reach) * 0.5 + lift
        via = torch.where((use == 4)[..., None], c + bias * (r[:, :, 7:8] - 0.5) * 210, via)
        direct = anchors(p, via, reach, goal_time * 0.5, goal_time, torch.zeros_like(p), t)
        # A direct stroke is also useful when already in contact.
        now = anchors(
            p, p, p + travel[..., None] * a, torch.zeros_like(t1), t2 - t1, torch.zeros_like(p), t
        )
        points = torch.where(
            (self.index < 40)[..., None, None],
            direct,
            torch.where((self.index >= 144)[..., None, None], now, arc),
        )
        return inverse(points, x[:, None], self.model.response)

    staged = False
    rim = False

    def penalty(self, y, boxes):
        # Forecast all eight rectangle corners. A center alone can be
        # comfortably in view even as a long arm crosses a boundary.
        corners = boxes[..., :2].unsqueeze(-2) + boxes[..., 2:].unsqueeze(-2) * self.model.signs
        levers = rot(corners.flatten(-3, -2)[:, None, None], y[..., None, 4:6])
        peaks = (y[..., None, 2:4] + levers - 255.5).abs().amax((-1, -2))
        touch = (peaks - 241).relu()
        outside = (peaks - 248).relu()
        hand = ((y[..., :2] - 255.5).abs().amax(-1) - 246).relu()
        risk = touch * 0.47 + outside * 3 + hand * 0.35
        return risk + 0.34 * risk.cumsum(-1)

    def cost(self, x, g, boxes, origin, tick, plans):
        y = self.model.rollout(x[:, None].expand(-1, self.n, -1), plans, boxes[:, None])
        goal = g[:, None, None]
        pos, turn, tip = distance(y, goal, origin[:, None, None])
        pose = torch.hypot(pos, turn * 57)
        joint = torch.hypot(pos, tip)
        passed = (self.t + tick).remainder(5) == 0
        landed = (joint < 16) & (turn < 0.28) & passed
        gap = torch.maximum(joint, turn * 56)
        delta = goal[..., 2:4] - y[..., 2:4]
        hand = y[..., :2] - y[..., 2:4]
        forward = (hand * unit(delta)).sum(-1)
        arm = hand.norm(dim=-1)
        reach = (arm - 53).clamp_min(0) + 0.42 * (forward + 12).clamp_min(0)
        far = (pose / 35).clamp(0, 1)
        escape = (y[..., 2:4] - 255.5).abs().amax(-1)
        edge = (escape - 195).relu() + 0.25 * ((y[..., :2] - 255.5).abs().amax(-1) - 237).relu()
        # Travel to a favorable contact while the object is far away.
        # Once it is placed, recover the fingertip at a grading checkpoint.
        weight = 1.0 - (pose - 6).clamp(0, 19) / 19
        q = (
            1.05 * pose
            + far * 0.38 * reach
            + 0.9 * edge
            + 0.028 * tip
            + weight * 0.25 * (tip.clamp_max(105) - 105)
        )
        shift = torch.minimum(q, pose * 0.39 + 0.49 * gap - 29 + edge)
        q = torch.where(passed & (pose < 24), shift, q)
        if self.staged:
            # Release the near-goal hand constraint for a second approach.
            # Follow with a phase that explicitly values arrival of the hand.
            # Recheck using only the current image at each control step.
            start, spin, _ = distance(x, g, origin)
            precise = (start < 8.0) & (spin < 0.18)
            schedule = tick.remainder(30)
            seek = (schedule >= 10) & (schedule < 20) & ~precise
            finish = (schedule >= 20) & (start < 18) & (spin < 0.30)
            wrist = 0.50 * tip + 1.6 * pose + edge
            approach = 1.25 * pose + (0.45 * far + 0.15) * reach + edge
            q = torch.where(seek[:, None, None], approach, q)
            q = torch.where(finish[:, None, None], wrist, q)
        q = torch.where(landed, -88 + gap + 0.33 * pose, q)
        if self.rim:
            q = q + self.penalty(y, boxes)
        return (q + self.t * 1.2).amin(-1) + 0.25 * q.mean(-1) + 0.05 * q[..., 0]

    def __call__(self, x, g, boxes, origin, tick, warm):
        fresh = self.fresh(x, g, boxes, tick)
        plans = torch.cat((fresh[:, : -self.keep], warm), 1)
        for i in range(2):
            value = self.cost(x, g, boxes, origin, tick, plans)
            best = pick(plans, value.topk(self.keep, largest=False).indices)
            if i == 0:
                noise = torch.randn_like(plans)
                perturb = noise * 0.73 + noise[:, :, :1] * 0.54
                plans = (
                    best.repeat(1, self.n // self.keep, 1, 1)
                    + self.rate[None, :, None, None] * perturb
                ).clamp(-1.0, 1.0)
        return best


class Staged(Search):
    """Alternate a precise object subgoal and a fingertip subgoal."""

    staged = True


class Guarded(Staged):
    """Discourage moving the outline or hand off the visible board."""

    rim = True


class Orbit:
    """One closed-loop RGB session per row. Only the model weights persist."""

    motion_only = False

    def __init__(self, fit=0, device="cpu", proposals=Search, explore=True, graph=True):
        self.model = load(fit, device, motion_only=self.motion_only)
        self.response = self.model.response.cpu().numpy()
        self.device = device
        self.search = proposals(self.model)
        self.explore = explore
        self.graph = graph and self.model.response.is_cuda
        self.capture = None

    def reset(self, initial, goal, seed=1900):
        self.tracks = [Track.start(a, b) for a, b in zip(initial, goal, strict=True)]
        n = len(initial)
        self.tick = 0
        self.v = np.zeros((n, 2))
        self.p = np.array([r.point for r in self.tracks])
        self.labels = np.array([r.label for r in self.tracks])
        self.com = COM[self.labels]
        self.boxes = CENTERED[self.labels]
        self.order = ORDER[self.labels]
        self.dest = np.array([r.destination for r in self.tracks])
        self.angle = np.array([r.target for r in self.tracks])
        self.centers = self.center(np.array([r.goal for r in self.tracks]), self.angle)
        self.offset = np.zeros(n, dtype=np.int32)
        first = np.array([r.phase for r in self.tracks])
        self.sweep = np.where(self.angle > first, -1.0, 1.0) * 2 * np.pi / self.order
        self.warm = torch.zeros(n, self.search.keep, self.search.h, 2, device=self.device)
        torch.manual_seed(seed)

    def center(self, origin, theta):
        co, si = np.cos(theta), np.sin(theta)
        a, b = self.com.T
        return origin + np.stack((co * a - si * b, si * a + co * b), -1)

    def observe(self, images):
        if self.tick:
            for r, image, guess in zip(self.tracks, images, self.p, strict=True):
                r.update(image, guess)
        hand = np.array([r.point for r in self.tracks])
        phase = np.array([r.phase for r in self.tracks])
        center = self.center(np.array([r.origin for r in self.tracks]), phase)
        turn = self.angle + self.offset * self.sweep
        if self.explore and self.tick and self.tick % 5 == 0:
            dp = np.linalg.norm(hand - self.dest, axis=-1)
            dc = np.linalg.norm(center - self.centers, axis=-1)
            gap = np.abs((phase - turn + np.pi) % (2 * np.pi) - np.pi)
            reach = (np.hypot(dp, dc) < 17.4) & (gap < 0.305) & (self.offset + 1 < self.order)
            self.offset += reach
            turn = self.angle + self.offset * self.sweep
            self.warm.masked_fill_(
                torch.as_tensor(reach, device=self.device)[:, None, None, None], 0.0
            )
        self.p = hand
        x = np.c_[hand, center, np.cos(phase), np.sin(phase), self.v]
        g = np.c_[self.dest, self.centers, np.cos(turn), np.sin(turn)]
        return x, g

    def query(self, *args):
        if not self.graph:
            return self.search(*args)
        if self.capture is None:
            self.args = [v.clone() for v in args]
            rng = torch.cuda.get_rng_state()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.search(*self.args)
            torch.cuda.current_stream().wait_stream(stream)
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture):
                self.output = self.search(*self.args)
            torch.cuda.set_rng_state(rng)
        for target, src in zip(self.args, args, strict=True):
            target.copy_(src)
        self.capture.replay()
        return self.output

    @torch.no_grad()
    def act(self, current):
        x, g = self.observe(current)
        data = [
            torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for v in (x, g, self.boxes, self.com, [self.tick])
        ]
        best = self.query(*data, self.warm)
        u = best[:, 0, 0].contiguous().cpu().numpy().copy()
        self.warm[:, :, :-1] = best[:, :, 1:]
        self.warm[:, :, -1] = 0
        self.p = self.p + 100 * self.response[0, 0] * u + self.response[1, 0] * self.v
        self.v = 100 * self.response[0, 1] * u + self.response[1, 1] * self.v
        self.tick += 1
        return u
