"""Try the common seven-system motor pathway inside the existing XYZ planner.

No three-cube model or learned per-task controller is loaded. The high-level
planner still uses explicit object positions and a manual pick-and-place routine.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa import kinematics, motor_stream

from . import chunk, trial
from . import protocol as p

SYSTEM = Path("models/multimodal/fiber13_motor_s0.pt")
SHA = "5520798924e0fd4c9e288812b6db7ecdfaaf4fe62c4a3c7800655fe4fde20555"
CAP = np.array([0.202, 0.202, 0.184, 0.081])


def fields(obs):
    """Convert OGBench oracle observations to the original single-cube sensor schema."""
    if obs.ndim != 2 or obs.shape[1] < 19:
        raise ValueError("Missing arm")
    pos = obs[:, 12:15] * 0.1 + np.array([0.425, 0.0, 0.0])
    yaw = np.arctan2(obs[:, 16], obs[:, 15])
    arm = np.column_stack((pos, yaw, obs[:, 17] / 3, np.zeros(len(obs)), obs[:, :6]))
    state = torch.as_tensor(arm, dtype=torch.float32)
    seen = torch.ones_like(state, dtype=torch.bool)
    seen[:, 5] = False
    touch = torch.as_tensor(obs[:, 18:19], dtype=torch.float32)
    return state, seen, touch


def servo(n, model, rounds):
    from fiber.multi.policy import metric, wrap

    from .control import Observation
    from .transport import Transport

    class Servo(Transport):
        """Same response as the public motion API, advanced one query at a time."""

        def __init__(self, n, model, rounds=3):
            self.count = n
            self.visual = None
            self.reader = Observation()
            self.net = model.motor
            self.rounds = rounds
            self.std = np.asarray(model.calibration["cube"].stats["state"][1][:5]) * np.array(
                [10, 10, 10, 1, 3]
            )
            self.weight_sha = SHA
            self.reset()

        def choose_step(self, u):
            a = torch.zeros(1, 16)
            a[0, :5] = torch.from_numpy(u)
            delta, cursor = motor_stream.advance(self.net, self.cursor, a)
            return delta[0, :5].numpy() * self.std, cursor

        def control(self, arm, t, yaw, fingers, speed):
            angle = math.atan2(arm[16], arm[15])
            desired = np.r_[10 * (t - metric(arm[12:15])), wrap(yaw - angle)]
            want = (0.82 * desired).clip(-CAP * speed, CAP * speed)
            u = np.r_[want / CAP, fingers].astype(np.float32)
            for _ in range(self.rounds):
                step, _ = self.choose_step(u)
                u[:4] = (u[:4] + 0.84 * (want - step[:4]) / CAP).clip(-1.0, 1.0)
            return u

        def forecast(self, x, u):
            delta, self.cursor = self.choose_step(u)
            out = chunk.advance(x, delta[:4])
            out[17] += delta[4]
            return out

    return Servo(n, model, rounds)


class Planner:
    def __init__(self, n, model, rounds=3):
        self.system = model
        self.ctrl = servo(n, model, rounds)
        self.reset()

    def reset(self):
        self.ctrl.reset()
        self.previous = torch.zeros(1, 2, 5)

    @torch.inference_mode()
    def __call__(self, x, goal):
        c = self.ctrl
        x = x.copy()
        state, seen, touch = fields(x[None])
        obs = self.system.encode("cube", state, self.previous, touch=touch, visible=seen)
        c.cursor = motor_stream.begin(c.net, obs)
        sequence = []
        for i in range(chunk.SIZE):
            if i and c.stage == "observe":
                u = np.zeros(5, np.float32)
                c.i += 1
                c.duration += 1
            else:
                u = c(x, goal).clip(-1, 1)
            x = c.forecast(x, u)
            sequence.append(
                (u, (trial.STAGES.index(c.stage), c.block), c.grasp_misses, x[12:19].copy())
            )
        actions, selected, missed, forecast = zip(*sequence, strict=True)
        us = np.stack(actions)
        self.previous = torch.from_numpy(us[None, -2:].copy())
        return (
            us,
            np.asarray(selected, np.uint8),
            np.asarray(missed),
            np.asarray(forecast, np.float32),
        )


def pilot(sizes, examples, rounds):
    torch.set_num_threads(1)
    model = kinematics.load_system(SYSTEM, sha256=SHA)
    for n in sizes:
        env = p.make(n)
        try:
            for r in rounds:
                start = time.monotonic()
                runs = []
                agent = Planner(n, model, r)
                for i in examples:
                    for t in range(1, 6):
                        d = chunk.episode(env, n, 42, t, i, "development", agent)
                        row = int(d["solved"]), d["length"], int(d["misses"])
                        print(n, r, i, t, *row, flush=True)
                        runs.append(row)
                print(
                    "total", n, r, *np.sum(runs, 0), round(time.monotonic() - start, 2), flush=True
                )
        finally:
            env.close()


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--sizes", type=int, nargs="+", choices=p.CAP, default=[2, 4, 8, 16])
    q.add_argument("--examples", type=int, nargs="+", choices=range(10), default=[6])
    q.add_argument("--rounds", type=int, nargs="+", default=[3])
    a = q.parse_args()
    pilot(a.sizes, a.examples, a.rounds)
