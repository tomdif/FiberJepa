"""Recover a route from the motion and appearance of a controllable region.

The fitted tables describe how a command changes each visual center and
the appearances occupying its future positions in an earlier frame. No
room templates, named colors, simulator coordinates or goal plans are
stored. Both frames are required to recover a static barrier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .receding import CONFIGS, Refine
from .route import Routes
from .shared.interface import controls, history, images
from .shared.tracker import load


@dataclass(frozen=True)
class Settings:
    start: int = 0
    margin: float = 1.35
    speed: float = 0.87
    rate: float = 0.70
    memory: bool = True
    straight: bool = False


def appearance_table(palette):
    q = np.indices((32, 32, 32), dtype=np.float32).reshape(3, -1).T * 8 + 4
    score = 2 * q @ palette.T - np.square(palette).sum(1)
    return score.argmax(1).astype(np.uint8)


def labels(frame, lookup):
    high = frame.astype(np.int32) >> 3
    return lookup[(high[..., 0] * 32 + high[..., 1]) * 32 + high[..., 2]]


def rates(data):
    """Estimate which colors are rarely reached, relative to their availability."""

    def distribution(rows):
        return (rows + 1) / (rows.sum(1, keepdims=True) + rows.shape[1])

    context = distribution(data["context"])
    visited = distribution(data["visited"])
    avoid = (context > 0.01) & (visited < 0.10 * context)
    values = np.linalg.svd(data["kernel"], compute_uv=False)
    regular = values[:, 1] / np.maximum(0.0001, values[:, 0])
    trust = np.clip((data["quality"] - 0.8) * 12.0, 0.0, 1.0) * np.clip((regular - 0.6) * 5, 0, 1)
    trust *= np.clip(((context * avoid).sum(1) - 0.015) * 25, 0.0, 1.0)
    return context, avoid, trust


class Mobility:
    def __init__(self, table, palette, settings):
        data = {k: v.cpu().numpy() for k, v in table.items()}
        self.lookup = appearance_table(palette.cpu().numpy())
        self.context, self.avoid, self.trust = rates(data)
        self.kernel = data["kernel"]
        self.radius = data["radius"]
        self.settings = settings
        self.cache = {}

    def identify(self, first, last, measure, previous):
        h = np.bincount(first.ravel(), minlength=len(self.trust)) / first.size
        affinity = np.sqrt(h[None] * self.context).sum(1)
        valid = (measure[:, :, 0].min(0) > 1.05) & (measure[:, :, 3].max(0) < 0.16)
        conf = self.trust * valid * np.clip((affinity - 0.9) * 20.0, 0.0, 1.0)
        rank = conf / (self.radius + 0.015) ** 0.25
        if previous is not None and conf[previous[0]] > 0.5:
            rank[previous[0]] *= 1.5
        k = rank.argmax()
        if conf[k] < 0.1:
            return None
        wall = self.avoid[k, first] & self.avoid[k, last]
        if wall.mean() < 0.015:
            return None
        return int(k), float(conf[k]), wall

    def route(self, wall, start, goal, margin):
        if self.settings.straight:
            return np.stack((start, goal))
        mask = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        key = (np.packbits(mask).tobytes(), round(margin, 1))
        if key not in self.cache:
            if len(self.cache) >= 24:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = Routes(1 - mask, margin=margin)
        return self.cache[key].path(start, goal)

    def movement(self, frame, goal, measure, prior, history, length):
        first, last = [labels(x, self.lookup) for x in (frame, goal)]
        found = self.identify(first, last, measure, prior)
        if found is None:
            return None
        k, trust, wall = found
        half = (len(first) - 1) / 2
        q, g = (measure[:, k, 1:3] + 1) * half
        kernel = self.kernel[k] * half
        factor = 1.0
        if self.settings.memory and prior is not None and prior[0] == k:
            motion = history.sum(0) @ kernel
            v = float(motion @ motion)
            factor = prior[2]
            if v > 4:
                z = float((q - prior[1]) @ motion) / v
                if z > 0.15:
                    factor += self.settings.rate * (np.clip(z, 0.3, 1.7) - factor)
        width = max(1.8, self.radius[k] * half)
        path = self.route(wall, q, g, self.settings.margin * width)
        ticks = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        speed = np.linalg.svd(kernel, compute_uv=False).min() * factor * self.settings.speed
        at = np.arange(length + 1) * speed
        points = np.column_stack([np.interp(at, ticks, x) for x in path.T])
        u = np.diff(points, axis=0) @ np.linalg.pinv(kernel * factor)
        return u.clip(-1, 1), trust, (k, q.copy(), factor)


class Guided(Refine):
    """Recenter the path family on an intermediate image point when supported."""

    def __init__(self, model, device, recipe, info, mobility, settings):
        from dataclasses import asdict

        super().__init__(model, device, recipe, info)
        if recipe.start != 0:
            raise ValueError("Start search at the first decision")
        self.field = Mobility(mobility, model.lens.measure.palette, settings)
        self.meta.update(
            model="Shared with mobility calibration",
            map_settings=asdict(settings),
            calibration_values=sum(t.numel() for t in mobility.values()),
        )

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        stamps = {0 if entry is None else entry[0] for entry in memory}
        if n != len(memory) or len(stamps) != 1:
            raise ValueError("Synchronous inputs")
        t = stamps.pop()
        if bool(t) != obs.replan or t < 0 or t % 5:
            raise ValueError("Clock")
        first, last, recent = images(obs.current), images(obs.goal), history(obs.history)
        rgb, desired, h = [torch.as_tensor(v, device=self.device) for v in (first, last, recent)]
        view = self.lens.read(rgb, desired)
        pair = torch.cat((rgb, desired))
        measures = self.lens.measure(pair).reshape(2, n, 24, -1).cpu().numpy()
        x, g = self.net.obs(pair).chunk(2)
        previous = torch.stack([entry[1] for entry in memory]) if t else x
        suffix = torch.stack([entry[2] for entry in memory]) if t else None
        seen = torch.full_like(x[:, :1], float(t > 0 and self.rule.memory))
        m = self.net.observe(x, previous, h, seen)
        updates = [None] * n

        def guide(base):
            if t < self.field.settings.start:
                return base
            path = np.zeros(tuple(base.shape), np.float32)
            weights = np.zeros(n, np.float32)
            for j in range(n):
                prior = memory[j][3] if t else None
                hit = self.field.movement(
                    first[j], last[j], measures[:, j], prior, recent[j], base.shape[1]
                )
                if hit is None:
                    continue
                path[j], weights[j], updates[j] = hit
            # Preserve contact-seeking paths where the learned contact
            # forecast is informative. Otherwise blend in the route target.
            w = torch.from_numpy(weights).to(base) * (1.0 - 2.0 * view.active).clamp(0.0, 1.0)
            return torch.lerp(base, torch.from_numpy(path).to(base), w[:, None, None])

        u = self.decide(x, g, h, m, view, t, suffix, previous, guide)
        state = [
            (t + 5, v.clone(), step[5:].clone(), memo)
            for v, step, memo in zip(x, u, updates, strict=True)
        ]
        return controls(u, obs.history.shape[-1], n), state


def policy(path, device="cpu", recipe="medium", settings=Settings()):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(Path(path))
    info["calibration"] = packet["calibration"]
    return Guided(model, device, CONFIGS[recipe], info, packet["mobility"], settings)
