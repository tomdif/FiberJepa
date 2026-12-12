"""Short-term object permanence and line-of-sight-aware rearrangement.

Each estimate may use the latest camera, past scans and the previous
commanded drop location. No current object state or task numbers enter.
"""

from __future__ import annotations

import numpy as np

from ..evaluate import sha
from .large import project, register
from .policy import ObjectFiber, rearrange
from .scene import SceneReader


class ObjectMemory:
    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.xyz = np.full((self.n, 3), np.nan)
        self.theta = np.zeros(self.n)
        self.trust = np.zeros(self.n)
        self.age = np.zeros(self.n, dtype=int)

    def moved(self, index, to):
        # A release invalidates any remembered pick location. The commanded
        # placement is a weak prior and is replaced at the next good scan.
        self.xyz[index] = to
        self.trust[index] = 0.35
        self.age[index] = 0

    def filter(self, x, yaw, std, level):
        inside = (x[:, 0] > 0.248) & (x[:, 0] < 0.602) & (abs(x[:, 1]) < 0.365)
        lost = (level[:, 4] > 0.65) | (std > 1.25) | ~inside
        use = lost & (self.trust > 0)
        x = x.copy()
        yaw = yaw.copy()
        x[use] = self.xyz[use]
        yaw[use] = self.theta[use]
        self.age += 1
        update = ~lost
        self.xyz[update] = x[update]
        self.theta[update] = yaw[update]
        self.trust[update] = 1.0
        self.age[update] = 0
        return x, yaw, use, lost


def blocking_cost(x, goal):
    """Postpone placements that would obscure or crowd a pending grasp."""
    n = len(goal)
    delta = goal[:, None, :] - x[None, :, :]
    need = np.linalg.norm(x - goal, axis=1) > 0.021
    pending = need[None] & (~np.eye(n, dtype=bool))
    px = np.abs(project(goal)[:, None, :] - project(x)[None, :, :])
    # Approximately 11 sensor pixels per cube width. Treat partially
    # occluded edges and reachable gripper clearance separately.
    overlap = np.clip(1.0 - px / 16.0, 0.0, 1.0).prod(2)
    obscures = overlap * (delta[:, :, 0] > 0.019)
    dist = np.linalg.norm(delta[:, :, :2], axis=2)
    crowded = np.clip((0.112 - dist) / 0.068, 0, 1) * (delta[:, :, 2] > -0.045)
    return ((1.05 * obscures + 0.77 * crowded) * pending).sum(1)


class TrackedFiber(ObjectFiber):
    def __init__(self, count, seed=0, mode="fiber", rounds=3, strategy="both"):
        register()
        self.memory = ObjectMemory(count)
        self.strategy = strategy
        super().__init__(count, seed, mode, rounds)
        path = f"models/dense_{seed}.pt"
        self.reader = SceneReader(path, count)
        self.meta.update(
            model="TrackedFiber", strategy=strategy, camera_pullback=0.1, vision_sha=sha(path)
        )

    def reset(self):
        super().reset()
        self.memory.reset()

    def goto(self, stage):
        if stage == "withdraw":
            self.memory.moved(self.block, self.to)
        super().goto(stage)

    def select(self, ee, yaw, cost, use, lost):
        j, to, buffer = rearrange(self.x, self.goal, ee, self.attempts + cost / 0.02)
        u = (self.yaw[j] - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        turn = yaw + u
        if abs(turn) > 2.9:
            turn -= np.sign(turn) * np.pi / 2
        return j, to, buffer, turn

    def choose(self, obs, ee, yaw):
        x, beta, self.std, self.layer = self.reader.decode(obs.image, self.empty)
        tracked, angles, use, lost = self.memory.filter(x, beta, self.std, self.layer)
        if self.strategy not in ("base", "order"):
            self.x, self.yaw = tracked, angles
        else:
            self.x, self.yaw = x, beta
            use[:] = False
        cost = np.zeros(self.count)
        if self.strategy in ("order", "both", "clearance"):
            cost = blocking_cost(self.x, self.goal)
        self.block, self.to, self.buffer, self.turn = self.select(ee, yaw, cost, use, lost)
        j = self.block
        self.source = self.x[j].copy()
        self.attempts[j] += 1
        self.log.append(
            dict(
                step=self.i,
                block=int(j),
                source=self.source.round(5).tolist(),
                dest=self.to.round(5).tolist(),
                yaw=float(self.turn),
                temporary=self.buffer,
                uncertainty=float(self.std[j]),
                from_memory=bool(use[j]),
                age=int(self.memory.age[j]),
                lost=np.flatnonzero(lost).tolist(),
                blocked_cost=float(cost[j]),
                raw_source=x[j].round(5).tolist(),
            )
        )
        self.scans += 1
