"""Navigate a moving contact contour and follow a time-dependent support point.

The disk should travel behind the required *change* of momentum, rather than
behind the nominal target. Use a target in velocity space. Reach it with a
bounded change in contact angle and compensate for the lag of the motor.
"""

import numpy as np
import torch

from .omni_v12_landing import coast_factor
from .omni_v12_pooled_contact import Memory as Prior
from .omni_v12_pooled_contact import fit as fit
from .omni_v12_stage import angle, rotate, supports, unit


def target_pose(edge, tip, axis, lever):
    p, n = edge
    # A tangential force transmitted by friction can change which point is
    # preferable on a flat face. Penalize grazing contacts.
    contact = p - 6.1 * n
    offset = contact[:, 0] * axis[1] - contact[:, 1] * axis[0]
    err = angle(-p, axis)
    cost = ((offset - lever) / 4.5) ** 2 + 1.6 * angle(-n, axis) ** 2 + err**2 + 0.054 * abs(angle(tip, p))
    return p[np.argmin(cost)]


class Memory(Prior):
    def start(self, x, g):
        super().start(x, g)
        if not self.view.ok:
            return
        self.contour = supports(self.view.template)
        self.radius = np.linalg.norm(self.contour[0], axis=1).max() + 4
        self.aim = None
        self.engaged = False
        self.long = False
        self.ready = 0
        self.last_v = np.zeros(2)
        self.committed = False
        self.steps = 0
        self.cap = {"feather": 0.62, "feather_soft": 0.48, "feather_firm": 0.76, "feather_axis": 0.62}[
            self.rule
        ]

    def send(self, change):
        u = (torch.from_numpy(change).float() - 4.87 * self.last) / 12.94
        return u / u.abs().max().clamp_min(1.0)

    def search(self, z):
        x = z.numpy()
        tip = x[:2] - x[2:4]
        d = self.view.goal[2:4] - x[2:4]
        v = self.vel[2:4].numpy()
        omega = float(self.vel[4])
        left = 20 - self.i
        if self.i == 0:
            self.long = abs(angle(-tip, d)) > 0.82
        if self.rule == "trail_mix" and not self.long:
            return super().search(z)
        t = max(1, left - 1)
        gain = 1 + coast_factor(t - 1, 0.95)
        # Optionally account for the rotation of the support through contact.
        yaw = x[4]
        target = self.goal[4].item()
        turn = target - yaw
        turn -= self.period * round(turn / self.period)
        free = v * 0.95
        needed = d / gain - free
        length = np.linalg.norm(d)
        speed = np.linalg.norm(v)
        if self.engaged and self.rule == "trail_je" and (left < 6 or speed > 2.5):
            return super().search(z)
        if (
            self.aim is not None
            and (
                needed @ self.aim < 0.28 or length < 7 or (self.steps == 1 and (1.18 * gain * speed > length))
            )
            and self.engaged
        ):
            self.committed = True
        if self.committed:
            # Avoid pulling the object off line during the commanded coast.
            if length < 9 or left <= 3 or np.linalg.norm(d - gain * free) < 14 or needed @ self.aim < 0.1:
                return self.send(1.4 * unit(tip) if np.linalg.norm(tip) < self.radius - 2 else np.zeros(2))
            self.committed = False
        axis = unit(d)
        if speed > 1.5 and not self.engaged:
            axis = unit(d - 0.50 * gain * free)
        if self.aim is None:
            self.aim = axis.copy()
        if not self.engaged:
            self.aim = unit(0.60 * self.aim + 0.40 * axis)
        else:
            self.aim = unit(0.8 * self.aim + 0.2 * axis)
        spin = np.clip((turn - omega * gain * 0.7) * self.view.rg**2 * 2.7 / max(length, 25), -7.0, 7.0)
        if self.rule == "feather_axis":
            spin = 0.0
        if self.rule == "trail_center":
            p = self.contour[0]
            loc = p[np.argmin(abs(angle(-p, rotate(self.aim, -yaw))))]
        else:
            loc = target_pose(self.contour, rotate(tip, -yaw), rotate(self.aim, -yaw), spin)
        target = rotate(loc, yaw)
        theta = angle(tip, target)
        r = np.linalg.norm(tip)
        if abs(theta) > 0.32 and not self.engaged:
            # First escape the pocket. Arc length is limited by motor speed.
            step = np.clip((r - self.radius + 7) * 0.078, 0.105, 0.635)
            radial = rotate(unit(tip), np.clip(theta, -step, step))
            return self.send(self.radius * radial - tip + free)
        approach = target - 3.0 * self.aim
        if not self.engaged and np.linalg.norm(approach - tip) > 3.0 and self.ready < 2 and left >= 5:
            self.ready += 1
            return self.send(approach - tip + free)
        self.engaged = True
        # Follow the rear surface in a series of small velocity increments.
        # A point on a spinning body has an additional rotational velocity.
        delta = target - tip
        drift = rotate(target, np.clip(turn / max(gain, 1), -0.15, 0.15)) - target
        correction = delta - np.dot(delta, self.aim) * self.aim
        follow = self.aim * np.clip((d @ self.aim) / gain, 0, 20)
        closure = np.clip(delta @ self.aim, -1.0, 3.0)
        self.steps += 1
        a = (
            (self.cap if self.steps == 1 or speed < 0.2 else 0.87) * follow
            + 0.45 * correction
            + drift
            + closure * self.aim * 0.55
        )
        return self.send(a)
