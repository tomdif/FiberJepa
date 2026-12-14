"""Re-observe after release. Use the same local feedback for every pick and place."""

from __future__ import annotations

import numpy as np

from fiber.multi.policy import metric, wrap

from .control import Feedback
from .routes import choose


class Transport(Feedback):
    def reset(self):
        super().reset()
        self.failures = []

    def choose(self, obs, ee, yaw):
        self.x, self.yaw, _, _ = self.reader.decode(obs.image, ())
        m = choose(self.x, self.yaw, self.goal, ee, yaw, self.attempts, self.failures)
        j = self.block = m.index
        self.to = m.destination
        self.buffer = m.temporary
        self.source = np.clip(self.x[j], [0.25, -0.35, 0.02], [0.60, 0.35, 0.35])
        self.turn = m.enter
        self.exit_angle = m.leave
        self.up = float(np.clip(max(float(self.x[:, 2].max()), self.to[2]) + 0.083, 0.133, 0.238))
        self.attempts[j] += 1
        self.log.append(
            dict(
                step=self.i,
                block=j,
                source=self.source.tolist(),
                dest=self.to.tolist(),
                yaw=self.turn,
                leave=self.exit_angle,
                temporary=m.temporary,
                risk=m.obstruction,
            )
        )

    def targets(self, obs, arm):
        ee = metric(arm[12:15])
        yaw = float(np.arctan2(arm[16], arm[15]))
        opened = arm[17]
        # A fully spread gripper sweeps through adjacent cubes. Servo the
        # pre-grasp and the withdrawal aperture from the driver joint.
        clear = float(np.clip((1.03 - opened) * 0.39, -0.45, 0.38))
        if self.stage == "observe":
            self.carry = False
            self.choose(obs, ee, yaw)
            self.goto("align")
        src = self.source
        dst = self.to
        if self.stage == "align":
            target = np.r_[src[:2], self.up]
            if (
                np.linalg.norm(ee - target) > 0.005 or abs(wrap(self.turn - yaw)) > 0.048
            ) and self.duration < 56:
                return target, self.turn, clear, 0.96
            self.goto("lower")
        if self.stage == "lower":
            goal = src.copy()
            goal[2] += 0.001
            if np.linalg.norm(ee - goal) > 0.0025 and self.duration < 28:
                return goal, self.turn, clear, 0.79
            self.goto("close")
        if self.stage == "close":
            if self.duration < 7:
                return src + np.array([0.0, 0.0, 0.0005]), self.turn, 0.48, 0.28
            self.carry = True
            self.goto("raise")
        if self.stage in ("raise", "cross", "lower_for_drop") and opened > 2.18:
            self.carry = False
            self.grasp_misses += 1
            self.failures = (self.failures + [(self.block, src.copy(), self.turn)])[-8:]
            self.goto("recover")
        if self.stage == "recover":
            if ee[2] >= self.up - 0.006 or self.duration >= 32:
                self.goto("observe")
            return np.r_[ee[:2], self.up], yaw, clear, 0.81
        if self.stage == "raise":
            if ee[2] < self.up - 0.005 and self.duration < 32:
                return np.r_[src[:2], self.up], self.turn, 0.48, 0.76
            self.goto("cross")
        if self.stage == "cross":
            goal = np.r_[dst[:2], self.up]
            if (
                np.linalg.norm(ee - goal) > 0.004 or abs(wrap(self.exit_angle - yaw)) > 0.036
            ) and self.duration < 65:
                return goal, self.exit_angle, 0.48, 0.74
            self.goto("lower_for_drop")
        if self.stage == "lower_for_drop":
            drop = dst + np.array([0.0, 0.0, 0.003])
            if np.linalg.norm(ee - drop) > 0.0026 and self.duration < 33:
                return drop, self.exit_angle, 0.48, 0.65
            self.carry = False
            self.goto("release")
        if self.stage == "release":
            if self.duration < 5:
                return dst + np.array([0.0, 0.0, 0.003]), self.exit_angle, clear, 0.18
            self.goto("withdraw")
        if self.stage == "withdraw":
            if ee[2] >= self.up - 0.006 or self.duration >= 32:
                self.goto("observe")
            return np.r_[dst[:2], self.up], self.exit_angle, clear, 0.86
        raise ValueError(self.stage)
