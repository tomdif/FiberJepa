"""Isolated RGB-only policy. No upstream imports or knowledge of task identities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.search import error
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend


def make(n_envs, device, name, seed):
    if name == "contour":
        base = ContourPolicy(n_envs, device, f"models/contour_{seed}.pt")
    else:
        options = {
            "tempo": {},
            "no_routes": {"waypoints": False, "branch": False},
            "pose_only": {"predictor": "poseonly"},
        }
        base = TempoPolicy(n_envs, device, seed=seed, **options[name])
    return Extend(base, prefix=25, final=300, corner=True)


def image_digest(x):
    raw = x.detach().cpu().contiguous().numpy()
    return np.frombuffer(hashlib.sha256(raw).digest(), dtype=np.uint8)


class Recorder:
    """Append a measurement and action per call. The grader may stop at any step."""

    def __init__(self, policy, path):
        self.policy = policy
        self.path = Path(path)

    @torch.no_grad()
    def reset(self, goal):
        p = self.policy
        p.reset(goal)
        with self.path.open("xb") as f:
            for x in (
                image_digest(goal),
                p.goal.cpu().numpy(),
                p.geometry.cpu().numpy(),
                p.board.matrices,
                p.board.ok,
            ):
                np.save(f, x, allow_pickle=False)

    @torch.no_grad()
    def act(self, images):
        p = self.policy
        step = p.tick
        command = p.act(images)
        d, angle = error(p.xyz, p.goal)
        stats = torch.stack([d, angle, p.last_cost, p.braking, p.override], 1)
        row = torch.cat([p.xyz, command, stats], dim=1)
        with self.path.open("ab") as f:
            if step == 0:
                np.save(f, image_digest(images), allow_pickle=False)
            np.save(f, row.cpu().numpy(), allow_pickle=False)
        return command


def make_policy(n_envs, device, arg=None):
    name, seed, path = arg.split(",", 2)
    return Recorder(make(n_envs, device, name, int(seed)), path)
