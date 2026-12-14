"""Execute visually inferred switch plans without light states or event times.

One optical instrument observes the start, a different instrument supplies
the goal. A learned robot response supplies arm commands on the cube schema.
The policy receives 19 arm channels. Only the harness can inspect ground truth.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch

from fiberjepa import kinematics, motor_stream, switches
from fiberjepa import switch_vision as optical

from . import event_fit as fit
from . import event_frames as frames
from . import kinetic, lights
from . import protocol as p

PHASES = ("approach", "press", "lift")


def fixture():
    env = lights.make()
    lights.reset(env, 42, 1)
    return env, frames.Lens(env)


def reset(env, lens, seed, task):
    goal = []
    base = env.reset

    def obtain(**kw):
        kw["options"]["render_goal"] = True
        x, info = base(**kw)
        goal.append(info["goal_rendered"])
        return x, info

    with (
        patch.object(env, "reset", obtain),
        patch.object(env.unwrapped, "render", lambda: lens.view(1)),
    ):
        x, truth = lights.reset(env, seed, task)
    p.check(
        len(goal) == 1 and goal[0].shape == (2, frames.SIDE, frames.SIDE, 3), "Missing goal image"
    )
    return x, truth, goal[0]


def system():
    torch.set_num_threads(1)
    return kinematics.load_system(kinetic.SYSTEM, sha256=kinetic.SHA)


class Motion:
    def __init__(self, net):
        self.net = net
        self.ctrl = kinetic.servo(fit.N, net, 3)
        self.reset()

    def reset(self):
        self.ctrl.reset()
        self.prev = torch.zeros(1, 2, 5)

    @torch.inference_mode()
    def __call__(self, arm, point, yaw, speed):
        p.check(arm.shape == (19,), "Only arm data")
        state, seen, touch = kinetic.fields(arm[None])
        context = self.net.encode("cube", state, self.prev, touch=touch, visible=seen)
        self.ctrl.cursor = motor_stream.begin(self.ctrl.net, context)
        u = self.ctrl.control(arm, point, yaw, 0.48, speed)
        self.prev = torch.cat([self.prev[:, 1:], torch.from_numpy(u[None, None])], dim=1)
        return u


METHODS = ("carry", "single", "initial", "linear")


class Gain:
    """Use the learned servo's initial proposal without iterative correction."""

    def reset(self):
        pass

    def __call__(self, arm, point, yaw, speed):
        from math import atan2

        from fiber.multi.policy import metric, wrap

        desired = np.r_[10 * (point - metric(arm[12:15])), wrap(yaw - atan2(arm[16], arm[15]))]
        want = (0.82 * desired).clip(-kinetic.CAP * speed, kinetic.CAP * speed)
        return np.r_[want / kinetic.CAP, 0.48].astype(np.float32)


class Planner:
    def __init__(self, network, mode="carry"):
        self.a, self.b = (fit.load(name)[0] for name in fit.RIGS)
        self.perm = optical.correspondence(self.a.pose, self.b.pose)
        p.check(mode in METHODS, "Unknown method")
        self.controller = Gain() if mode == "linear" else Motion(network)
        self.mode = mode

    def reset(self, picture):
        self.begin(self.b.votes(picture))

    def begin(self, votes):
        self.controller.reset()
        self.goal_votes = votes.copy()
        self.goal = switches.parity(self.goal_votes < 0, self.b.inverse)[self.perm]
        self.votes = None
        self.stage = "observe"
        self.active = -1
        self.intended = []
        self.branches = 0
        self.failed = 0
        self.scans = []
        self.original = self.goal.copy()

    def observe(self, sample, pos):
        if sample is None:
            sample = np.zeros(24, np.float32)
        if self.votes is None or self.mode == "single":
            self.votes = sample
        else:
            # Compare the expected and unchanged signs on the affected
            # lights only. Ask if the intervention occurred.
            j = self.active
            same = (np.sign(self.votes) * sample) @ self.a.flips[j]
            if same <= 0:
                self.votes = self.a.effect(self.votes, j)
            else:
                self.failed += 1
            self.votes = self.votes + sample
        now = switches.parity(self.votes < 0, self.a.inverse)
        goal = self.goal
        if (now == goal).all():
            # The environment is still running. Test the next likely
            # alternative based solely on which lights were uncertain.
            k = int(np.argsort(abs(self.goal_votes), kind="stable")[self.branches % len(goal)])
            goal = self.original ^ self.b.inverse[k, self.perm].astype(bool)
            self.goal = goal
            self.branches += 1
        required = np.flatnonzero(now ^ goal)
        self.active = min(required, key=lambda j: (np.linalg.norm(pos[:2] - self.a.pose[j, :2]), j))
        self.intended.append(self.active)
        self.scans.append((sample.copy(), self.votes.copy(), goal.copy()))
        self.change("approach")

    def change(self, stage):
        self.stage = stage
        self.elapsed = 0

    def step(self, arm, snapshot):
        return self.advance(arm, lambda: self.a.votes(snapshot()))

    def advance(self, arm, snapshot):
        p.check(arm.shape == (19,), "Only arm data")
        pos = arm[12:15].astype(float) * 0.1 + [0.425, 0, 0]
        if self.stage == "observe":
            self.observe(
                None if self.mode == "initial" and self.votes is not None else snapshot(), pos
            )
        m = self.a.pose[self.active]
        point, yaw = m[:3], float(m[3])
        target = point + [0, 0, 0.063]
        speed = 0.94
        if self.stage == "approach" and (
            (np.linalg.norm(pos[:2] - target[:2]) < 0.006 and pos[2] > 0.164 and arm[17] > 2.4)
            or self.elapsed >= 55
        ):
            self.change("press")
        if self.stage == "press" and (
            (pos[2] < point[2] - 0.001 and self.elapsed >= 2) or self.elapsed >= 10
        ):
            self.change("lift")
        if self.stage == "press":
            target = point - [0, 0, 0.011]
            speed = 0.75
        u = self.controller(arm, target, yaw, speed)
        stage = self.stage
        if self.stage == "lift" and (pos[2] >= 0.164 or self.elapsed >= 24):
            self.change("observe")
        self.elapsed += 1
        return np.clip(u, -1, 1).astype(np.float32), PHASES.index(stage)


def pilot(count, mode):
    from . import lights_fit

    agent = Planner(system(), mode)
    env, lens = fixture()
    try:
        for i in range(count):
            for task in range(1, 6):
                x, truth, goal = reset(env, lens, p.seed_for(42, task, i, "development"), task)
                agent.reset(goal)
                prev = lights_fit.switches(x)[0]
                switches_seen = 0
                for j in range(lights.CAP):
                    u, stage = agent.step(x[:19].copy(), lambda: lens.view(0))
                    x, ok, stop = p.step(env, u)
                    b = lights_fit.switches(x)[0]
                    if not (prev == b).all():
                        switches_seen += 1
                        prev = b
                    if stop:
                        break
                print(
                    mode,
                    i,
                    task,
                    int(ok),
                    j + 1,
                    switches_seen,
                    len(agent.intended),
                    agent.failed,
                    agent.branches,
                    flush=True,
                )
    finally:
        lens.close()
        env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("mode", choices=METHODS)
    opts = parser.parse_args()
    pilot(opts.count, opts.mode)
