"""Pick where to apply a force and when to release it.
A lever arm sets the spin-to-translation ratio. The hand must match the
velocity at the contact, which differs from velocity at the center.
Image registration breaks ties between shapes with similar silhouettes.
"""

import cv2
import numpy as np
import torch

from .omni_v12_landing import Landing, coast_factor
from .omni_v12_stage import angle, rotate, supports, unit, waypoint


def branch(start, goal, view):
    a = view.goal[4]
    k = view.order
    phi = a + np.arange(k) * 2 * np.pi / k
    uv = np.stack(np.meshgrid(np.arange(-14, 15), np.arange(-14, 15)), -1)
    uv = uv[np.linalg.norm(uv, axis=-1) < view.rg * 0.80]

    def sample(im, coords):
        return cv2.remap(im, coords.astype(np.float32)[:, None, :], None, cv2.INTER_LINEAR).astype(float)[
            :, 0
        ]

    src = sample(start, uv + view.c)
    errors = []
    for q in phi:
        other = sample(goal, rotate(uv, q) + view.goal[2:4])
        errors.append(np.square((other - src).clip(-30, 30)).mean())
    # Compare equivalent rotations separated by half a turn.
    score = np.array(errors[: k // 2]) + np.array(errors[k // 2 :])
    t = phi[np.argmin(score)]
    return t - np.pi * round(t / np.pi)


def impulse_pose(shape, tip, delta, turn, rg, density):
    p, n = shape
    r = p - 6.1 * n
    length = max(np.linalg.norm(delta), 10.0)
    axis = unit(delta)
    arm = r[:, 0] * axis[1] - r[:, 1] * axis[0]
    required = turn * rg**2 * density / length
    side = abs(angle(-n, axis))
    reach = abs(angle(p, tip))
    # Prefer application along the normal and within the friction cone.
    loss = (
        ((arm - required) / 5.5) ** 2 + 0.31 * side**2 + 6.0 * np.maximum(0, side - 0.63) ** 2 + 0.016 * reach
    )
    j = loss.argmin()
    local = axis + np.array([-r[j, 1], r[j, 0]]) * turn / length
    return p[j], local


class Wrench(Landing):
    def start(self, x, g):
        super().start(x, g)
        self.rule = self.method
        self.method = "tap"
        self.state = "route"
        self.age = 0
        self.phase = 0
        if not self.view.ok:
            return
        tip = self.view.previous[:2] - self.view.c
        d = self.view.goal[2:4] - self.view.c
        if abs(angle(-tip, d)) < 0.85 and self.rule != "force_all":
            self.state = "normal"
        self.shape = supports(self.view.template)
        self.outer = np.max(np.linalg.norm(self.shape[0], axis=1)) + 5.0
        if self.view.order == 4 and self.rule != "blind_seam":
            self.goal[4] = float(branch(x, g, self.view))
            self.period = np.pi

    def search(self, z):
        if self.state == "normal":
            return super().search(z)
        left = 20 - self.i
        c = z[2:4].numpy()
        tip = z[:2].numpy() - c
        v = self.vel[2:4].numpy()
        d = self.goal[2:4].numpy() - c
        decay = 0.961
        gain = coast_factor(left - 1, decay)
        need = d - gain * v
        yaw = float(z[4])
        turn = float(self.goal[4]) - yaw - gain * float(self.vel[4])
        turn = turn - self.period * round(turn / self.period)
        self.age += 1
        if self.state == "glide":
            self.phase += 1
            if self.phase == 1 and np.linalg.norm(v) < self.expected * 0.79:
                return self.strike
            if self.phase <= 2:
                return -self.last * 0.36
            if np.linalg.norm(v) < 1.2 or (self.rule == "force_update" and np.linalg.norm(need) > 15.0):
                self.state = "normal"
                return super().search(z)
            return self.last * 0.0
        if left < 5 or np.linalg.norm(need) < 8.0:
            self.state = "normal"
            return super().search(z)
        if self.age == 1 or np.linalg.norm(v) > 0.9:
            density = {"force_thin": 1.15, "force_max": 3.0}.get(self.rule, 2.0)
            self.point, self.line = impulse_pose(
                self.shape, rotate(tip, -yaw), rotate(need, -yaw), turn, self.view.rg, density
            )
        point, line = rotate(self.point, yaw), rotate(self.line, yaw)
        pad = point - 4.0 * unit(line)
        nxt, behind = waypoint(tip, pad, self.outer)
        if behind:
            if np.linalg.norm(tip - pad) < 2.5 or self.phase >= 2:
                speed = np.clip(np.linalg.norm(d) / max(gain, 2.0) / 18.6, 0.11, 1.0)
                self.strike = torch.tensor((line + 0.076 * (pad - tip)) * speed, dtype=torch.float32)
                self.expected = speed * 18.0
                self.state = "glide"
                self.phase = 0
                return self.strike
            self.phase += 1
        a = (torch.tensor(nxt - tip + v, dtype=torch.float32) - 4.87 * self.last) / 12.94
        return a / a.abs().max().clamp_min(1.0)
