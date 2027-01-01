"""Search visible contact points in the object's frame and then launch.
Each candidate is scored with a four-frame, action-conditioned prediction
and a passive rollout. Stage without touching, replanning just before impact.
"""

import numpy as np
import torch

from .omni_v12_skim import Memory as adapt
from .omni_v12_skim import fit as fit
from .omni_v12_stage import angle, rotate, supports, unit
from .omni_v12_tap_data import servo, tap
from .omni_v12_tap_fit import SCALE, contexts, frame, inputs


def wrap(a, period):
    return a - period * np.rint(a / period)


def strikes(pos, refine):
    power = np.linspace(0.24, 1.13, 19 if refine else 10)
    theta = np.linspace(-0.58, 0.58, 19 if refine else 9)
    p, t = map(np.ravel, np.meshgrid(power, theta))
    local = np.stack([-p * np.cos(t), -p * np.sin(t)], 1)
    return local @ frame(pos)


class Shooter:
    def __init__(self, net, rule, context):
        self.model = net
        self.mode = rule
        self.rot, self.rho = context
        self.engaged = False
        self.done = False

    def start(self, x, g):
        from .omni_v12_inertia_views import View
        from .omni_v12_momentum import rotation_target

        self.view = View(x, g)
        self.i = 0
        self.last = np.zeros(2)
        self.queue = []
        self.wait = 0
        if not self.view.ok:
            return
        self.prev = self.view.previous.copy()
        self.target, self.period = rotation_target(self.view, g)
        self.edge = supports(self.view.template)
        self.radius = np.linalg.norm(self.edge[0], axis=1).max() + 4.0
        self.pad = None
        self.estimate = None

    def solve(self, z, rel, horizon, refine):
        # Evaluate all possible impact points in the initial object frame.
        yaw = z[4]
        r = rotate(rel, -yaw)
        v = strikes(r, refine)
        k = v.shape[1]
        u = v.reshape(-1, 2)
        mapped = rotate(u, yaw) @ self.rot.T
        u /= np.maximum(1.0, abs(mapped).max(1, keepdims=True))
        c = contexts(self.edge, r, self.view.rg)
        x = inputs(c.repeat(k, axis=0), u, r.repeat(k, axis=0))
        y = self.model(torch.from_numpy(x)).numpy().reshape(len(r), k, 4, 3) * SCALE
        drift = 0.30 * y[:, :, 2] + 0.70 * y[:, :, 3]
        rem = np.maximum(0, horizon - 4)
        gain = self.rho * (1 - self.rho**rem) / (1 - self.rho)
        end = y.sum(2) + drift * gain[:, None, None]
        endpoint = end[:, :, :2] @ frame(r)
        dest = rotate(self.view.goal[2:4] - z[2:4], -yaw)
        dist = np.linalg.norm(endpoint - dest, axis=2)
        turn = abs(wrap(end[:, :, 2] + yaw - self.target, self.period))
        w = 32.0 if self.mode == "spin" else 20.0
        # Penalize the fastest shots since the goal must persist at the end.
        cost = dist + w * turn + 0.20 * abs(drift[:, :, :2]).sum(2)
        if not refine:
            a = angle(z[:2] - z[2:4], rel)
            cost += ((2.5 if self.mode == "near" else 0.65) * abs(a))[:, None]
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        self.estimate = np.r_[rotate(endpoint[i, j], yaw), end[i, j, 2], cost[i, j]].tolist()
        return i, rotate(u[i * k + j], yaw)

    def propose(self, z):
        tip = z[:2] - z[2:4]
        if self.done:
            return self.queue.pop(0) if self.queue else np.zeros(2, np.float32)
        if self.pad is None:
            p = self.edge[0][::2]
            choices = p + 2.45 * unit(p)
            # Estimate time left for propulsion, correcting for an arc detour.
            gap = np.linalg.norm(choices - tip, axis=1)
            arc = abs(angle(tip, choices))
            cost = np.where(arc > 0.34, np.ceil(arc / 0.49) + 3, 2 + (gap > 10).astype(int))
            if self.mode == "rest":
                cost += 1
            i, _ = self.solve(z, choices, 19 - cost, False)
            self.pad = choices[i]
        target = rotate(self.pad, z[4])
        theta = angle(tip, target)
        if abs(theta) > 0.29 and self.i < 10 and not self.wait:
            step = np.clip((np.linalg.norm(tip) - self.radius + 7) * 0.078, 0.11, 0.61)
            nxt = self.radius * rotate(unit(tip), np.clip(theta, -step, step))
            return servo(nxt - tip, self.last, self.rot)
        n = 3 if self.mode == "rest" else 2
        if self.wait < n and self.i < 13:
            self.wait += 1
            return servo(target - tip, self.last, self.rot)
        _, power = self.solve(z, tip[None], np.array([max(4, 19 - self.i)]), True)
        self.engaged = self.done = True
        self.queue = list(tap(unit(tip), power, self.rot))
        return self.queue.pop(0)

    @torch.inference_mode()
    def act(self, x):
        if not self.view.ok:
            return np.zeros(2, np.float32)
        z = self.view.sense(x)
        if z is None:
            z = self.prev
        self.prev = z
        u = self.propose(z)
        self.i += 1
        self.last = u @ self.rot
        return u


def Memory(net, rule, context):
    if context[1] < 0.77 or rule == "delay":
        return adapt(net, "delay", context)
    return Shooter(net, rule, context)
