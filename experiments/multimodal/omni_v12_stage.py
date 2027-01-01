"""Infer a contact pose by solving for the surface normal and lever arm.
Reach it on a collision-free arc before giving control to a learned model.
Only initial and current images and the known command limit are used.
"""

import numpy as np
import torch

from .omni_v12_inertia_views import wrap
from .omni_v12_landing import Landing, coast_factor


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-5)


def angle(a, b):
    return np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))


def rotate(x, a):
    c, s = np.cos(a), np.sin(a)
    return x @ np.array([[c, s], [-s, c]])


def supports(grid):
    # Sample the outermost contact contour of the expanded occupancy.
    phi = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    rays = np.stack([np.cos(phi), np.sin(phi)], 1)
    x = np.arange(46.0, 0.0, -0.25)[None, :, None] * rays[:, None, :]
    p = np.rint(48 + x).astype(int)
    s = grid[0, p[:, :, 1], p[:, :, 0]]
    idx = (s <= 0).argmax(1)
    i = np.arange(len(idx))
    q = x[i, idx]
    nhat = unit(grid[1:, p[i, idx, 1], p[i, idx, 0]].T)
    return q, nhat


def plan_contact(shape, tip, travel, turn, rg, rule):
    p, out = shape
    # Angular and translational impulse have common magnitude. Their ratio
    # depends on the perpendicular distance between the force and the centre.
    axis = unit(travel)
    aim = axis if rule == "radial" else -out
    lever = p[:, 0] * aim[..., 1] - p[:, 1] * aim[..., 0]
    ideal = turn * (rg**2) / max(np.linalg.norm(travel), 12.0)
    normal = angle(-out, axis)
    approach = np.abs(angle(p, tip))
    cost = normal**2 + 0.20 * angle(-p, axis) ** 2 + 0.034 * approach
    if rule != "radial":
        cost = cost + 0.54 * ((lever - ideal) / rg) ** 2
    j = cost.argmin()
    line = unit(0.25 * -out[j] + 0.75 * axis)
    return p[j], line


def waypoint(tip, pad, outer):
    # Limit the angle subtended by each chord so it stays outside the
    # bounding circle while we change sides. Enter only on the last leg.
    phase = angle(tip, pad)
    theta = abs(phase)
    if theta < 0.21 or (theta < 0.39 and np.linalg.norm(tip) > outer - 1):
        return pad, True
    allowed = np.clip((np.linalg.norm(tip) - outer + 5) / 8, 0.07, 0.58)
    return outer * rotate(unit(tip), np.clip(phase, -allowed, allowed)), False


class Stage(Landing):
    def start(self, x, g):
        super().start(x, g)
        self.rule = self.method
        self.method = "tap"
        self.status = "route"
        if not self.view.ok:
            return
        tip = self.view.previous[:2] - self.view.c
        d = self.view.goal[2:4] - self.view.c
        threshold = {"arc": 0.9, "radial": 0.9, "kick": 0.9, "wide": 0.57, "always": 0.0}.get(self.rule, 1.0)
        if abs(angle(-tip, d)) < threshold:
            self.status = "handoff"
        self.shape = supports(self.view.template)
        self.outer = np.max(np.linalg.norm(self.shape[0], axis=1)) + 5.7
        a = self.goal[4].item()
        self.start_angle = a - self.period * round(a / self.period)
        self.hit = 0
        self.inside = 0
        self.age = 0

    def search(self, z):
        if self.status == "handoff":
            return super().search(z)
        left = 20 - self.i
        c = z[2:4].numpy()
        tip = z[:2].numpy() - c
        v = self.vel[2:4].numpy()
        # Compensate for a drifting body while moving between sides.
        d = self.goal[2:4].numpy() - c
        need = d - coast_factor(left - 1, 0.956) * v
        yaw = float(z[4])
        turn = wrap(self.start_angle - yaw)
        k = left - 1
        self.age += 1
        if self.status == "strike":
            self.hit += 1
            if self.hit <= 1 and np.linalg.norm(v) < self.speed * 12.0:
                return self.pulse
            self.status = "handoff"
            return -self.last * 0.32
        if left < 5 or np.linalg.norm(need) < 10.0:
            self.status = "handoff"
            return super().search(z)
        if self.age == 1 or np.linalg.norm(v) > 0.8:
            self.point, self.line = plan_contact(
                self.shape, rotate(tip, -yaw), rotate(need, -yaw), turn, self.view.rg, self.rule
            )
        point, line = rotate(self.point, yaw), rotate(self.line, yaw)
        pad = point - 4.9 * line
        nxt, behind = waypoint(tip, pad, self.outer)
        if behind:
            self.inside += 1
            if np.linalg.norm(tip - pad) < 3.7 or self.inside >= 3:
                if self.rule in ["kick", "wide", "always"]:
                    self.speed = np.clip(
                        np.linalg.norm(d) / max(coast_factor(k - 1, 0.952), 2) / 17.8, 0.16, 0.97
                    )
                    self.pulse = torch.tensor(
                        unit(line + (pad - tip) * 0.074) * self.speed, dtype=torch.float32
                    )
                    self.status = "strike"
                    return self.pulse
                self.status = "handoff"
                return super().search(z)
        a = (torch.tensor(nxt - tip + v, dtype=torch.float32) - 4.87 * self.last) / 12.94
        return a / a.abs().max().clamp_min(1.0)
