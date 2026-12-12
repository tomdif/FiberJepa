"""Plan the two possible parallel gripper axes around each square block."""

import numpy as np

from .memory import TrackedFiber
from .policy import rearrange, wrap


def jaw_risk(x, base, theta):
    """Estimate clearance along the approach, accounting for nearby objects."""
    dv = x[None, :, :] - base[:, None, :]
    c, s = np.cos(theta), np.sin(theta)
    lateral = np.abs(c[:, :, None] * dv[:, None, :, 0] + s[:, :, None] * dv[:, None, :, 1])
    opening = np.abs(c[:, :, None] * dv[:, None, :, 1] - s[:, :, None] * dv[:, None, :, 0])
    # Local lateral footprint and an open or closing finger's travel.
    other = (dv[:, :, 2] > -0.027) & ~np.eye(len(base), dtype=bool)
    tang = np.clip((0.041 - lateral) / 0.018, 0.0, 1.0)
    long = np.clip((0.084 - opening) / 0.026, 0.0, 1.0) * np.clip(
        (opening + 0.001) / 0.020, 0.0, 1.0
    )
    return (tang * long * other[:, None]).sum(2)


def axes(yaw, cube_yaw):
    """Closest wrist orientation for each of the two distinct pick axes."""
    d = (cube_yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    options = np.stack([d, d + np.where(d > 0, -np.pi / 2, np.pi / 2)], 1) + yaw
    return np.where(np.abs(options) > 2.94, options - np.sign(options) * np.pi, options)


class ClearanceFiber(TrackedFiber):
    def reset(self):
        super().reset()
        self.failed = []
        self.first_bias = np.zeros(self.count)

    def goto(self, stage):
        if stage == "recover":
            # Do not blindly repeat a failed grasp of the same object.
            self.failed = (self.failed + [(self.block, self.source.copy(), self.turn)])[-6:]
        elif stage == "withdraw":
            self.failed = [k for k in self.failed if k[0] != self.block]
        super().goto(stage)

    def select(self, ee, yaw, cost, use, lost):
        theta = axes(yaw, self.yaw)
        pick = jaw_risk(self.x, self.x, theta)
        place = jaw_risk(self.x, self.goal, theta)
        retry = np.zeros_like(pick)
        penalty = np.zeros(self.count)
        for age, (j, x, a) in enumerate(reversed(self.failed)):
            weight = 0.82**age * np.exp(-0.5 * np.square((x - self.x[j]) / 0.031).sum())
            retry[j] += weight * (np.cos(theta[j] - a) ** 6)
            penalty[j] += 0.38 * weight
        risk = pick + 0.26 * place + 0.95 * retry + 0.08 * np.abs(wrap(theta - yaw))
        preferred = risk.argmin(1)
        avoid = 0.53 * cost + 0.55 * risk.min(1) + penalty + 0.75 * (lost & ~use) + 0.16 * use
        j, to, buf = rearrange(self.x, self.goal, ee, self.attempts + avoid / 0.02)
        self.last_risk = risk[j]
        return j, to, buf, theta[j, preferred[j]]

    def choose(self, obs, ee, yaw):
        super().choose(obs, ee, yaw)
        self.log[-1].update(jaw_scores=self.last_risk.round(4).tolist())
