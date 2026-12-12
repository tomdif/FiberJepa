"""Rework an out-of-tolerance stack from its actual support, after initial placement."""

import numpy as np

from .clearance import axes, jaw_risk
from .evidence import EvidenceFiber
from .large import project


def buffer(x, g, j):
    table = np.mgrid[0.328:0.525:0.025, -0.25:0.251:0.028].reshape(2, -1).T
    candidates = np.column_stack([table, np.full(len(table), 0.02)])
    busy = np.vstack([x, g])
    margin = np.linalg.norm(table[:, None] - busy[None, :, :2], axis=2).min(1)
    image = np.linalg.norm(project(candidates)[:, None] - project(busy)[None], axis=2).min(1)
    cost = (
        np.minimum(0.14, margin)
        + 0.002 * np.minimum(22, image)
        - 0.08 * np.linalg.norm(table - x[j, :2], axis=1)
    )
    return candidates[cost.argmax()]


def repair(x, g, tolerance, active=False):
    gap = np.linalg.norm(x - g, axis=1)
    bad = gap >= tolerance
    if not bad.any() or (not active and gap.max() >= 0.021):
        return None
    # Finish a lower level first. Moving a different stack is wasted work.
    level = np.rint((g[:, 2] - 0.02) / 0.04)
    score = gap.clip(max=0.2) - 0.25 * level
    j = int(np.argmax(np.where(bad, score, -10)))
    over = (np.linalg.norm(x[:, :2] - x[j, :2], axis=1) < 0.04) & (x[:, 2] > x[j, 2] + 0.027)
    if over.any():
        k = int(np.argmax(np.where(over, x[:, 2], -1.0)))
        return k, buffer(x, g, k), True
    conflict = (
        (np.linalg.norm(x[:, :2] - g[j, :2], axis=1) < 0.044)
        & (np.arange(len(g)) != j)
        & (x[:, 2] > g[j, 2] - 0.025)
    )
    if conflict.any():
        k = int(np.argmax(np.where(conflict, x[:, 2], -1.0)))
        return k, buffer(x, g, k), True
    return j, g[j].copy(), False


class Precise(EvidenceFiber):
    def __init__(self, count, seed=0, mode="fiber", tolerance=0.008):
        self.tolerance = tolerance
        super().__init__(count, seed, mode)
        self.meta.update(precision_repair=tolerance)

    def reset(self):
        self.repairing = False
        super().reset()

    def select(self, ee, yaw, cost, use, lost):
        default = super().select(ee, yaw, cost, use, lost)
        selection = repair(self.x, self.goal, self.tolerance, self.repairing)
        if selection is None:
            self.repairing = False
            return default
        self.repairing = True
        j, to, temporary = selection
        theta = axes(yaw, self.yaw)
        risk = (
            jaw_risk(self.x, self.x, theta)
            + 0.25 * jaw_risk(self.x, self.goal, theta)
            + 0.065 * np.abs(theta - yaw)
        )
        for i, prior, angle in self.failed:
            if i == j and np.linalg.norm(prior - self.x[j]) < 0.026:
                risk[j] += 0.8 * np.cos(theta[j] - angle) ** 6
        self.last_risk = risk[j]
        return j, to, temporary, theta[j, risk[j].argmin()]

    def choose(self, obs, ee, yaw):
        super().choose(obs, ee, yaw)
        self.log[-1].update(repair=self.repairing)
