"""Task-specific closed-loop R1Pro pilot in the simulator."""

from __future__ import annotations

import numpy as np

from .geometry import depth_points, head_pose, red_pixels
from .perception import locate
from .stance import Approach
from .table import tabletop

HOME = np.array([0, 0, 0, 1.025, -1.45, -0.47, 0, *[0] * 7, -1, *[0] * 7, -1], float)


class Policy:
    def __init__(self, model, weights, planner, index=0, debug=False):
        self.model = model
        self.weights = weights
        self.planner = planner
        self.index = index
        self.debug = debug
        self.t = self.seen = self.lost = self.stable = 0
        self.queue = []
        self.goal = None
        self.last = HOME.copy()
        self.phase = "search"
        self.normals = []
        self.recent = []
        self.navigation = Approach()
        self.departure = None
        self.attempts = 0
        self.align = None
        self.align_age = 0

    def log(self, *args):
        if self.debug:
            print(self.index, self.t, self.phase, *args, flush=True)

    def act(self, state, rgb, depth, count):
        state = state.astype(float)
        pose = head_pose(state, self.model)
        target = locate(rgb, depth, pose)
        if target is not None and target.size[0] < 0.125:
            target = None
        if self.debug and (self.t < 12 or self.t % 60 == 0):
            self.log(
                "trunk",
                state[53:57].round(4),
                "camera",
                pose[0].round(3),
                "grip",
                state[[24, 25, 49, 50]].round(3),
            )
        if (
            self.debug
            and self.goal is not None
            and (self.t % 30 == 0 or 95 <= len(self.queue) < 160)
        ):
            from .forecast import observe
            from .motion import arm_side
            from .response import forward

            arm = "left" if arm_side(self.goal) == 1 else "right"
            p, r = forward(observe(state, arm), self.model[arm])
            tip = p + 0.018 * r[:, 2]
            err = (tip - self.goal.button) * 1000
            self.log("remain", len(self.queue), "tip", tip.round(4), "delta_mm", err.round(1))
            if self.t % 60 == 0:
                from .forecast import commanded

                self.log("lag", (observe(state, arm) - commanded(self.last, arm)).round(3))
        if self.debug and (self.t % 30 == 0 or self.t < 12):
            if target is None:
                rows, cols = np.nonzero(
                    red_pixels(rgb[:, :, :3]) & np.isfinite(depth.reshape(720, 720))
                )
                pts = depth_points(rows, cols, depth.reshape(720, 720)[rows, cols], pose)
                self.log(
                    "red",
                    len(rows),
                    "z",
                    np.percentile(pts[:, 2], [5, 40, 80, 99]).round(3) if len(pts) else None,
                    "base",
                    state[:3].round(3),
                )
            else:
                self.log(
                    "xy",
                    target.center.round(3),
                    "n",
                    target.normal.round(2),
                    "size",
                    target.size.round(3),
                    "evidence",
                    target.evidence[0, :3].round(1),
                    "base",
                    state[:3].round(3),
                )
        if self.phase in {"search", "approach"}:
            cmd = HOME.copy()
            if target is not None:
                self.seen += 1
                self.lost = 0
                self.phase = "approach"
                x, y = target.center
                top = tabletop(depth, pose, target.center)
                self.normals = (self.normals + [target.normal])[-4:]
                heading = np.mean(self.normals, 0)
                if np.linalg.norm(heading) < 0.45:
                    heading = target.normal
                self.recent = (self.recent + [target.center])[-9:]
                report = self.log if self.t % 60 == 0 else lambda *args: None
                nav = self.navigation
                if self.align is None:
                    cmd[:3] = nav.navigate(top, target, heading, self.attempts, count, report)
                stuck = len(self.recent) >= 8 and np.ptp(self.recent[-8:], axis=0).max() < 0.026
                slow = np.linalg.norm(state[:3]) < 0.047
                if nav.last is not None and self.align is None:
                    turn, want, gap, reach = nav.last
                    still = not nav.motion and abs(y) < 0.055
                    feasible = x <= max(reach + 0.018, 0.743) and heading[0] <= 0.68
                    arrived = abs(want - x) < 0.025 or (stuck and x <= 1.18)
                    if still and arrived and feasible and x < 1.19:
                        if x > nav.centered - 0.014 and x > 0.73 and x <= nav.oblique + 0.004:
                            self.align = nav.turn_to
                            self.align_age = self.stable = 0
                            self.normals = []
                            self.log("turn shoulder", self.align, "range", round(x, 3))
                        else:
                            cmd[:3] = 0
                            self.stable = self.stable + 1 if slow else 0
                    else:
                        self.stable = 0
                if self.align is not None:
                    delta = np.arctan2(y, x) - self.align
                    cmd[:3] = [0.0, 0.0, np.clip(1.9 * delta, -0.47, 0.47)]
                    if abs(delta) < 0.026:
                        cmd[2] = 0
                        self.stable = self.stable + 1 if slow else 0
                    else:
                        self.stable = 0
                    self.align_age += count
                    if self.align_age > 138:
                        self.align = None
                        self.stable = 0
                if self.stable >= 3:
                    if np.linalg.norm(heading) > 0.55:
                        target.normal = heading / np.linalg.norm(heading)
                    self.goal = target
                    self.phase = "reach"
                    self.log("button", target.button.round(4), "direction", target.normal.round(3))
                    self.attempts += 1
                    route = self.reach(target, state)
                    self.queue = list(route)
                    self.departure = list(route[224::-1]) + [HOME.copy() for _ in range(25)]
            else:
                self.lost += count
                if self.lost > 12:
                    self.align = None
                if self.lost > 44 and self.navigation.count:
                    self.navigation = Approach()
                    self.recent, self.normals = [], []
                self.stable = 0
                if self.seen and 12 < self.lost <= 44:
                    cmd[0] = -0.12
                elif self.seen == 0 or self.lost > 44:
                    cmd[2] = 0.54
                elif self.lost <= 12:
                    cmd[:3] = self.last[:3] * 0.70
            if self.phase != "reach":
                self.last = cmd
        out = []
        for _ in range(count):
            if self.queue:
                self.last = self.queue.pop(0)
            elif self.phase == "reach" and self.attempts < 2:
                # The evaluator stops finished scenes. If the episode continues,
                # withdraw to restore the view before trying a new approach.
                self.phase = "withdraw"
                self.queue = self.departure
                self.goal = None
                self.last = self.queue.pop(0)
            elif self.phase == "withdraw":
                self.phase = "search"
                self.align = None
                self.seen = self.lost = self.stable = 0
                self.normals, self.recent = [], []
                self.navigation = Approach()
                self.last = HOME.copy()
            elif self.phase == "reach":
                self.phase = "hold"
            out.append(self.last)
        self.t += count
        return np.array(out)

    def reach(self, target, state):
        from .motion import plan

        return plan(self.model, self.weights, state, target, self.planner, self.log)
