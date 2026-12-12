"""Use only RGB observations to change the canonical frame and contact features."""

import torch

from experiments.transfer.planners import Controller, Proposals
from fiber.contour.outline import read
from fiber.contour.pose import PhaseSensor
from fiber.pro.model import local, rot
from fiber.pro.policy import Packed, Policy
from fiber.pro.search import error, unit

from .compile import align, prepare
from .paths import proposals
from .refine import refine


def vertices(centers, sizes):
    lo, hi = centers - sizes, centers + sizes
    return torch.stack(
        [
            lo[:, 0],
            torch.stack([hi[:, 0, 0], lo[:, 0, 1]], 1),
            torch.stack([lo[:, 0, 0], hi[:, 0, 1]], 1),
            hi[:, 0],
            torch.stack([lo[:, 1, 0], hi[:, 1, 1]], 1),
            hi[:, 1],
        ],
        1,
    )


class AlignedSensor:
    def __init__(self, sensor):
        self.raw = sensor
        self.phase = None

    def __call__(self, images):
        code = self.raw(images)
        return torch.cat([code[:, :4], rot(code[:, 4:6], self.phase)], 1)


class Search(Proposals):
    def __init__(self, model, arm, ablation="fiber"):
        super().__init__(model, ablation)
        self.arm = arm
        if "quad" in arm:
            self.n, self.iters = 96, 4
        elif "tri" in arm:
            self.n, self.iters = 128, 3
        elif "six" in arm:
            self.n, self.iters = 64, 6
        if "wide" in arm:
            self.jitter = 0.37
        elif "fine" in arm:
            self.jitter = 0.13
        self.left = torch.tensor(14.0, device=self.device)
        self.tight = "deadline" in arm
        self.fast = "rush" in arm
        self.projection = "bind" in arm or "pathfit" in arm
        if self.projection:
            prepare(self)

    def __call__(self, x, g, warm, scale):
        return refine(self, x, g, warm, scale)

    def approach(self, x, g, count):
        if ("brush" in self.arm or "sprint" in self.arm) and self.method != "smooth":
            return proposals(self, x, g, count)
        return super().approach(x, g, count)

    def commands(self, x, points):
        if self.fast:
            frac = self.times * (1.93 if "race" in self.arm else 1.51)
            i = frac.long().clamp(1, self.h)
            extended = torch.cat(
                [x[:, None, None, :2].expand(-1, points.shape[1], 1, -1), points], 2
            )
            points = torch.lerp(
                extended[:, :, i], extended[:, :, (i + 1).clamp_max(self.h)], (frac - i)[:, None]
            )
        if self.projection and self.method != "static":
            return align(self, x, points)
        if "reach" in self.arm and self.method != "static":
            h = x[:, None, 6:10].expand(-1, points.shape[1], -1)
            paths = torch.cat([(points - x[:, None, None, :2]).flatten(-2), h], -1)
            # Reallocate clipped travel over subsequent actions, using the
            # linear impulse response on the free-space path.
            raw = (paths @ self.affine).unflatten(-1, (self.h, 2))
            u = raw.clamp(-1.0, 1.0)
            for lag in (1, 2, 4):
                residual = raw - u
                raw = u + torch.nn.functional.pad(residual[:, :, :-lag], (0, 0, lag, 0))
                u = raw.clamp(-1.0, 1.0)
            return u
        return super().commands(x, points)

    def cost(self, x, g, a, scale):
        b, n = a.shape[:2]
        start = x[:, None].expand(-1, n, -1)
        y = self.m.rollout(start.flatten(0, 1), a.flatten(0, 1)).view(b, n, self.h, -1)
        dist, angle = error(y, g[:, None, None])
        metric = (dist.square() + (angle * scale[:, None, None]).square()).sqrt()
        closer = torch.maximum(dist / 8.45, angle / 0.337)
        success = (1.15 - closer).clamp(0.0, 0.42) * 16.0
        corners = y[..., None, 2:4] + rot(self.m.rim.view(b, n, 1, 6, 2), y[..., None, 4:6])
        over = ((corners - 111.5).abs().amax((-1, -2)) - 109.4).clamp_min_(0.0)
        effort = a.square().sum(-1)
        desired = y[..., 2:4] - unit(g[:, None, None, 2:4] - y[..., 2:4]) * 21.0
        side = (y[..., :2] - desired).norm(dim=-1)
        guide = (side - 26.0).clamp_min_(0.0)
        motion = y[..., 12:14].norm(dim=-1) + 20.0 * y[..., 14].abs()
        v = metric - success + 3.4 * over + 0.06 * guide
        penalty = (0.05 * effort + 0.27 * over).cumsum(-1)
        total = v + penalty + 0.16 * self.times + 0.10 * motion
        if "pace" in self.arm:
            left = self.left.clamp(1.0, self.h)
            delta = self.times - left
            ratio = (dist / 8.55).square() + (angle / 0.342).square()
            gap = closer * 0.54 + ratio.sqrt() * 0.46
            progress = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
            gapcost = gap * 8.4 - (1.17 - closer).clamp(0.0, 0.46) * 28.0
            quality = gapcost + 3.1 * over + 0.075 * guide + 0.21 * over.cumsum(-1)
            # Charge for a delayed start, including a delayed first contact.
            idle = (1.0 - progress / 12).clamp_min(0.0).cumsum(-1)
            total = (
                quality
                + self.times * 1.13
                + 0.055 * motion
                + delta.clamp_min(0.0) * 23.0
                + idle * 0.64
            )
            weights = (1.0 - delta).clamp(0.0, 1.0)
            return total.amin(-1) + 0.33 * (quality * weights).sum(-1) / weights.sum()
        if "urgent" in self.arm:
            left = self.left.clamp(1.0, self.h)
            delta = self.times - left
            excess = (closer - 0.92).clamp_min(0.0)
            quality = (
                metric * 0.57 + excess * 4.9 + 3.4 * over + 0.12 * guide + 0.22 * over.cumsum(-1)
            )
            bonus = (1.20 - closer).clamp(0.0, 0.48) * 24.0
            # Distinct costs for reaching at the limit and beyond the limit.
            total = (
                quality - bonus + self.times * 1.45 + 0.06 * motion + delta.clamp_min(0.0) * 16.0
            )
            weights = (1.0 - delta).clamp(0.0, 1.0)
            return total.amin(-1) + 0.52 * (quality * weights).sum(-1) / weights.sum()
        if self.tight:
            # The object has to settle in time for ten consecutive in-range observations.
            left = self.left.clamp(1.0, self.h)
            delta = self.times - left
            value = (
                metric * 0.65
                + closer * 3.5
                - (1.18 - closer).clamp(0.0, 0.52) * 28
                + 3.4 * over
                + 0.095 * guide
                + (0.01 * effort + 0.28 * over).cumsum(-1)
            )
            total = value + 0.7 * self.times + 0.14 * motion + delta.clamp_min(0) * 10.0
            return total.amin(-1) + 0.27 * value.mean(-1) + 0.08 * guide[..., -1]
        return total.amin(-1) + 0.16 * v.mean(-1) + 0.07 * guide[..., -1]


class Contour(Controller):
    @torch.no_grad()
    def __init__(self, n, device, checkpoint, arm, ablation="fiber", graph=True):
        super().__init__(n, device, checkpoint, ablation, graph=False)
        if ":" in arm:
            from fiber.contour.model import FrameJEPA

            name, arm = arm.split(":", 1)
            path = checkpoint.replace("pro_", name + "_")
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["step"] + 1 != ck["steps"]:
                raise ValueError("Unfinished fit")
            self.model = FrameJEPA(**ck["config"])
            self.model.load_state_dict(ck["model"])
            self.model.eval().requires_grad_(False).to(self.device)
        self.search = Search(self.model, arm, ablation)
        self.correction = (
            2 if "square" in arm else 1 if "radius" in arm else 0.5 if "half" in arm else 0
        )
        if self.correction:
            from fiber.contour.model import descriptor

            self.nominal = descriptor(self.model.offset, self.model.radius)
            self.model.gain = torch.ones(n * self.search.n, 1, device=self.device)
        self.dynamic = "shape" in arm
        if self.dynamic:
            self.sensor = (
                PhaseSensor(self.sensor, device) if "lock" in arm else AlignedSensor(self.sensor)
            )
        for k in ("offset", "radius", "rim"):
            v = getattr(self.model, k)
            setattr(self.model, k, v.repeat(n * self.search.n, 1, 1))
        self.solver = Packed(self.search, n, graph)

    @torch.no_grad()
    def reset(self, goals):
        if self.dynamic:
            observed = torch.as_tensor(read(goals.cpu().numpy()), device=self.device)
            if isinstance(self.sensor, PhaseSensor):
                self.sensor.calibrate(goals, observed)
            else:
                self.sensor.phase = local(observed[:, :2], self.sensor.raw(goals)[:, 4:6])
            self.geometry = observed
            boxes = observed[:, 2:10].reshape(len(observed), 2, 4)
            centers, radii = boxes[:, :, :2], boxes[:, :, 2:]
            if self.correction:
                from fiber.contour.model import descriptor

                ratio = self.nominal / descriptor(centers, radii)
                self.model.gain.copy_(
                    ratio.pow(self.correction).repeat_interleave(self.search.n, dim=0)
                )
            for key, value in zip(
                ("offset", "radius", "rim"), (centers, radii, vertices(centers, radii)), strict=True
            ):
                getattr(self.model, key).copy_(value.repeat_interleave(self.search.n, dim=0))
        Policy.reset(self, goals)

    @torch.no_grad()
    def act(self, images):
        self.search.left.fill_(16 - self.tick)
        return super().act(images)
