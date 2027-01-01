"""Lift the cost of lateral errors by moving alongside the coasting object.
Let the object travel while the pusher circles it. A second transient
contact acts on the velocity error instead of the displacement to the goal.
All estimates are from current and preceding rendered images.
"""

import numpy as np

from .omni_v12_float_contact import target_pose
from .omni_v12_landing import coast_factor
from .omni_v12_skim import Memory as previous
from .omni_v12_skim import Skim
from .omni_v12_skim import fit as fit
from .omni_v12_stage import angle, rotate, unit


class Intercept(Skim):
    def __init__(self, net, context, mode):
        super().__init__(net, "delay", *context)
        self.mode2 = mode

    def start(self, x, g):
        super().start(x, g)
        self.after = 0
        self.maneuver = False
        self.struck = 0
        self.history = []
        self.estimate = None
        self.point = None

    def search(self, z):
        x = z.numpy()
        self.history.append(x[2:].copy())
        if not self.engaged:
            return super().search(z)
        self.after += 1
        if self.after < 3:
            return super().search(z)
        t = 20 - self.i
        r = x[:2] - x[2:4]
        # Average the two most recent differences after the initial pulse.
        v = (self.history[-1] - self.history[-3]) * (self.rho / (1.0 + self.rho))
        w = v[2]
        v = v[:2]
        if self.struck:
            self.struck += 1
            if self.struck == 2:
                return self.send(3.0 * unit(r) + v * self.rho)
            return self.send(np.zeros(2))
        gap = self.view.goal[2:4] - x[2:4]
        gain = coast_factor(t - 1, self.rho)
        miss = gap - gain * v
        err = float(self.goal[4]) - x[4] - gain * w
        err -= self.period * round(err / self.period)
        if self.mode2 == "side":
            direct = unit(v)
            miss = miss - 0.83 * (miss @ direct) * direct
        length = np.linalg.norm(miss)
        need = unit(miss)
        dev = self.mode2 == "tight"
        if not self.maneuver and (t < 5 or length < (10 if dev else 14) or np.linalg.norm(v) < 0.9):
            return super().search(z)
        self.maneuver = True
        self.estimate = [float(length), float(err), self.struck]
        if t == 1 or length < 6:
            return self.send(1.6 * unit(r) if np.linalg.norm(r) < self.radius else np.zeros(2))
        # Choose an offset when a small torque helps remove the spin.
        if self.mode2 in ["offset", "tight"]:
            lever = np.clip(err * self.view.rg**2 * 2 / max(length, 12.0), -7.0, 7.0)
            pad = target_pose(self.contour, rotate(r, -x[4]), rotate(need, -x[4]), lever)
            contact = rotate(pad, x[4] + self.rho * w)
        else:
            p = self.contour[0]
            axis = rotate(need, -x[4])
            contact = rotate(p[np.argmin(abs(angle(-p, axis)))], x[4] + self.rho * w)
        theta = angle(r, contact)
        following = v * self.rho
        if abs(theta) > 0.33:
            # Prefer a short outward escape if the pusher is tucked in a corner.
            radius = self.radius + (1.8 if self.mode2 == "wide" else -0.6)
            da = np.clip((np.linalg.norm(r) - radius + 8.0) * 0.077, 0.13, 0.59)
            point = radius * rotate(unit(r), np.clip(theta, -da, da))
            return self.send(point - r + following)
        # Cancel inward velocity after a short transverse impulse.
        remaining = 1.0 + coast_factor(max(t - 2, 0), self.rho)
        diff = contact - r
        if np.linalg.norm(diff) > 5.5 and t > 3:
            return self.send(diff - 1.8 * need + following)
        self.struck = 1
        self.estimate[-1] = 1
        push = np.clip(0.60 * length / remaining, 1.0, 9.0)
        if self.mode2 == "light":
            push *= 0.60
        return self.send(diff + following + push * need)


def Memory(net, rule, context):
    if context[1] < 0.77 or rule == "delay":
        return previous(net, "delay", context)
    return Intercept(net, context, rule)
