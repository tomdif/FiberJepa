"""Combine a calibrated image observer with the released motor model.

The planner only sees the nineteen arm channels, the task's cube count
and colors, and RGB views. Numeric target coordinates are a separate
control. Camera reads occur only on the boundaries where a new object
can be chosen.
"""

from __future__ import annotations

import argparse
import time
from functools import lru_cache

import numpy as np
import torch

from fiberjepa import kinematics

from . import cameras, kinetic, sight
from . import protocol as p

ORIGIN = np.array([0.425, 0.0, 0.0])


def state(arm, poses):
    """Encode only the estimates needed by the common selector."""
    n = len(poses)
    if arm.shape != (19,) or poses.shape != (n, 5):
        raise ValueError("Expected the arm vector and optical estimates only")
    slots = np.zeros((n, 9), np.float64)
    slots[:, :3] = (poses[:, :3] - ORIGIN) * 10
    slots[:, 7] = np.cos(poses[:, 3])
    slots[:, 8] = np.sin(poses[:, 3])
    return np.concatenate((arm, slots.ravel()))


@lru_cache
def weights():
    torch.set_num_threads(1)
    return kinematics.load_system(kinetic.SYSTEM, sha256=kinetic.SHA)


class Visual:
    def __init__(self, n, goal, *, coordinates=False):
        self.n = n
        self.actor = kinetic.Planner(n, weights())
        self.memory = None
        self.destination = None
        if coordinates:
            if goal.shape != (n, 3):
                raise ValueError("Expected XYZ control")
            self.goal = goal.copy()
        else:
            self.destination = sight.detect(goal, n)
            self.goal = (self.destination[:, :3] - ORIGIN) * 10

    def observe(self):
        return self.actor.ctrl.stage == "observe"

    def __call__(self, arm, images=None):
        if self.observe() != (images is not None):
            raise ValueError("Wrong exposure schedule")
        if images is not None:
            self.memory = sight.detect(images, self.n, self.memory)
        obs = state(arm, self.memory)
        return self.actor(obs, self.goal)


def acquire(env, cam, n, seed, t):
    """Use the goal frame hook at reset. The physics and end test stay as upstream."""
    from unittest.mock import patch

    b = env.unwrapped

    class Targets:
        def reset(self, *, seed, options):
            x, info = env.reset(seed=seed, options=dict(options, render_goal=True))
            self.frames = info["goal_rendered"].copy()
            return x, info

    targets = Targets()
    with patch.object(b, "render", cam):
        x, g = p.reset(targets, n, seed, t)
    frames = targets.frames
    p.check(frames.shape == (len(cameras.ANGLES), cameras.SIDE, cameras.SIDE, 3), "Missing goals")
    return x, g, frames


def preview(n, index, tasks, coordinates=False):
    env = cameras.camera_env(n)
    p.reset(env, n, 42, 1)
    cam = cameras.Cameras(env)
    for t in tasks:
        x, g, goal = acquire(env, cam, n, p.seed_for(42, t, index, "development"), t)
        actor = Visual(n, g if coordinates else goal, coordinates=coordinates)
        now = time.monotonic()
        steps = 0
        masks = []
        dg = np.linalg.norm(g - actor.goal, axis=1) * 100
        errors = []
        m = None
        while True:
            images = cam() if actor.observe() else None
            actions, moves, misses, _ = actor(x[:19].copy(), images)
            if images is not None:
                real = p.positions(x) * 0.1 + ORIGIN
                err = 1000 * np.linalg.norm(actor.memory[:, :3] - real, axis=1)
                selected = moves[0, 1]
                errors.append(err[selected])
                masks.append((actor.memory[:, 4] == 0).sum())
                if err[selected] > 6 and len(errors) < 42:
                    print(
                        "chosen",
                        n,
                        t,
                        steps,
                        selected,
                        round(float(err[selected]), 2),
                        real[selected].round(3),
                        actor.memory[selected].round(3),
                        flush=True,
                    )
            for a, m in zip(actions, misses, strict=True):
                x, ok, stop = p.step(env, a)
                steps += 1
                if stop:
                    break
            if stop:
                break
        print(
            n,
            t,
            index,
            int(ok),
            steps,
            m,
            len(errors),
            "missing",
            sum(masks),
            "max goal and pick mm",
            round(float(max(dg)), 2),
            round(float(max(errors)), 2),
            round(time.monotonic() - now, 2),
            flush=True,
        )
    cam.close()
    env.close()


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("n", type=int, choices=(8, 12, 16))
    q.add_argument("--index", type=int, default=1)
    q.add_argument("--tasks", nargs="+", type=int, default=list(range(1, 6)))
    q.add_argument("--coordinates", action="store_true")
    preview(**vars(q.parse_args()))
