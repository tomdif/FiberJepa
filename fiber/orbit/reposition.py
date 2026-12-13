"""Leave a stationary contact before attempting a different side of the object."""

from __future__ import annotations

import numpy as np
import torch

from .planner import Guarded, Orbit, Staged


def normalize(x):
    return x / np.maximum(1.0e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def directions(x, g, boxes, count):
    p, b = x[:, :2], x[:, 2:4]
    co, si = x[:, 4], x[:, 5]
    r = p - b
    along = np.c_[r[:, 0] * co + r[:, 1] * si, r[:, 1] * co - r[:, 0] * si]
    y = along[:, None] - boxes[:, :, :2]
    q = y - np.clip(y, -boxes[:, :, 2:], boxes[:, :, 2:])
    n = np.linalg.norm(q, axis=-1)
    wt = np.exp(-(n - n.min(1, keepdims=True)) / 8.0)
    away = (normalize(q) * wt[..., None]).sum(1)
    world = np.c_[away[:, 0] * co - away[:, 1] * si, away[:, 1] * co + away[:, 0] * si]
    d = normalize(world + 0.20 * normalize(r))
    tangent = np.stack([-d[:, 1], d[:, 0]], 1)
    toward = b - g[:, 2:4]
    sign = np.where((tangent * toward).sum(1) > 0, 1.0, -1.0) * np.where(count % 2 == 0, 1.0, -1.0)
    lateral = sign[:, None] * tangent
    # First move away from all nearby surfaces, even at an inside corner.
    return np.stack([normalize(d + 0.12 * lateral), normalize(0.44 * d + lateral), lateral], 1)


class Reposition(Orbit):
    planner = Staged

    def __init__(self, fit=0, device="cpu", explore=True, graph=True):
        super().__init__(
            fit=fit, device=device, proposals=self.planner, explore=explore, graph=graph
        )

    def reset(self, initial, goal, seed=1900):
        super().reset(initial, goal, seed)
        self.releases = np.zeros(len(initial), dtype=int)
        self.planned = np.zeros((len(initial), 3, 2))
        self.move = np.zeros(len(initial), dtype=bool)

    def observe(self, images):
        x, g = super().observe(images)
        if self.tick % 5 == 0:
            if self.tick >= 15:
                shift = np.linalg.norm(x[:, 2:4] - self.prev[:, 2:4], axis=-1)
                spin = np.linalg.norm(x[:, 4:6] - self.prev[:, 4:6], axis=-1)
                position = np.linalg.norm(x[:, 2:4] - g[:, 2:4], axis=-1)
                rotation = np.linalg.norm(x[:, 4:6] - g[:, 4:6], axis=-1)
                hand = np.linalg.norm(x[:, :2] - g[:, :2], axis=-1)
                blocked = (shift + spin * 46 < 5) & (np.hypot(position, hand) > 17)
                change = (rotation > 0.27) | (position > 11)
                self.move = blocked & change
                self.planned = directions(x, g, self.boxes, self.releases)
                self.releases += self.move
            self.prev = x
        return x, g

    @torch.no_grad()
    def query(self, x, g, boxes, origin, tick, warm):
        plans = super().query(x, g, boxes, origin, tick, warm)
        j = self.tick % 5
        if j < 3 and self.move.any():
            mask = torch.as_tensor(self.move, device=self.device)
            want = self.planned[:, j] * 32.0
            end = np.clip(self.p + want, 22, 489)
            cmd = np.clip(
                (end - self.p - self.response[1, 0] * self.v) / (100 * self.response[0, 0]),
                -1.0,
                1.0,
            )
            replace = torch.as_tensor(cmd, dtype=plans.dtype, device=self.device)
            plans = plans.masked_fill(mask[:, None, None, None], 0.0)
            plans[:, 0, 0] = torch.where(mask[:, None], replace, plans[:, 0, 0])
        return plans


class Predictive(Reposition):
    """Resolve the next image's rotational ambiguity around a predicted pose.

    The one-step forecast is conditioned on the actual selected command,
    including deviations when backing away. No future frame is available.
    """

    @torch.no_grad()
    def query(self, x, g, boxes, origin, tick, warm):
        plans = super().query(x, g, boxes, origin, tick, warm)
        pred = self.model.advance(x, plans[:, 0, 0], boxes)[0]
        turn = torch.atan2(pred[:, 5], pred[:, 4]).cpu().numpy()
        pos = pred[:, 2:4].cpu().numpy()
        for i, tr in enumerate(self.tracks):
            delta = (float(turn[i]) - tr.phase + np.pi) % (2 * np.pi) - np.pi
            tr.phase += np.clip(delta, -1.22, 1.22)
        # If the camera loses the shape completely, retain a dead reckoning
        # estimate. A new image, when available, supersedes the prediction.
        for i, tr in enumerate(self.tracks):
            co, si = np.cos(tr.phase), np.sin(tr.phase)
            xx, yy = self.com[i]
            tr.origin = pos[i] - np.array([xx * co - yy * si, xx * si + yy * co])
        return plans


class Rim(Predictive):
    """Prefer rotations consistent with potential contact in the target frame."""

    planner = Guarded

    def reset(self, initial, goal, seed=1900):
        super().reset(initial, goal, seed)
        initial = self.center(
            np.array([r.origin for r in self.tracks]), np.array([r.phase for r in self.tracks])
        )
        lever = self.dest - self.centers
        shift = normalize(self.centers - initial)
        moment = lever[:, 0] * shift[:, 1] - lever[:, 1] * shift[:, 0]
        informative = (
            (np.abs(moment) > 12) & (np.linalg.norm(lever, axis=-1) < 108) & (self.order == 4)
        )
        self.sweep = np.where(informative, np.copysign(abs(self.sweep), moment), self.sweep)


class MotionOnly(Rim):
    """Same planner and forecast architecture, no next-embedding training loss."""

    motion_only = True
