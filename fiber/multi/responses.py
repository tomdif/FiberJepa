"""Baselines for the independent eight-cube controller comparison."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..evaluate import sha
from .bench import play
from .evidence import EvidenceFiber
from .grip import load
from .policy import metric, wrap

AFFINE = Path("models/palm_affine.npz")
METHODS = ("fiber", "linear", "affine", "state")


def increment(a, b):
    delta = b[..., 12:15] - a[..., 12:15]
    turn = np.arctan2(
        b[..., 16] * a[..., 15] - b[..., 15] * a[..., 16],
        b[..., 15] * a[..., 15] + b[..., 16] * a[..., 16],
    )
    return np.concatenate([delta, turn[..., None]], -1)


def feature(arm, prior, command):
    return np.concatenate(
        (arm[..., 6:12], arm[..., 15:19], prior, command, np.ones_like(prior[..., :1])), axis=-1
    )


def fit():
    # Triple play, same arm measurements and action convention as the network.
    # Include command history and a measured velocity to give the linear control
    # a way to compensate for inertia.
    def data(val):
        with np.load(play(3, val)) as q:
            x = q["observations"][:, :19].astype(np.float64)
            a = q["actions"].astype(np.float64)
            end = q["terminals"].astype(bool)
        idx = np.flatnonzero(~end)
        idx = idx[(idx > 0) & ~end[idx - 1]]
        x0 = x[idx]
        v = increment(x[idx - 1], x0)
        design = np.c_[a[idx], feature(x0, v, a[idx - 1])]
        return design, increment(x0, x[idx + 1])

    x, y = data(False)
    coef = np.linalg.lstsq(x, y, rcond=1.0e-7)[0]
    for _ in range(5):
        err = np.linalg.norm(y - x @ coef, axis=-1)
        w = 1.0 / (1.0 + (err / 0.018) ** 2)
        xx = x.T * w
        coef = np.linalg.solve(xx @ x + np.eye(x.shape[1]) * 0.02, xx @ y)
    print("train transitions", len(x), "gain", coef[:4], flush=True)
    del x, y
    x, y = data(True)
    net = load("models/grip_0.pt")
    raw = x[:, :4] @ net.kernel.numpy()
    for label, pred in [("static", raw), ("affine", x @ coef)]:
        gap = pred - y
        print(
            label,
            len(x),
            "translation mm",
            np.linalg.norm(gap[:, :3], axis=1).mean() * 100,
            "yaw rad",
            np.abs(gap[:, 3]).mean(),
            flush=True,
        )
    np.savez(AFFINE, coef=coef)


class Comparison(EvidenceFiber):
    def __init__(self, seed, method):
        super().__init__(8, seed, "linear" if method == "linear" else "fiber")
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.meta["comparison"] = method
        if method == "affine":
            with np.load(AFFINE) as d:
                self.coeff = d["coef"]
            self.inverse = np.linalg.inv(self.coeff[:4])
            self.meta.update(dynamics_sha=sha(AFFINE), coefficients=self.coeff.size)
        elif method == "state":
            file = f"models/state_grip_{seed}.pt"
            net = load(file)
            torch.testing.assert_close(net.kernel, self.net.kernel, atol=1.0e-5, rtol=1.0e-5)
            self.net = net
            self.inv = torch.linalg.inv(self.net.kernel)
            self.meta["dynamics_sha"] = sha(file)

    def reset(self):
        super().reset()
        self.last_pose = None
        self.last_command = np.zeros(5, np.float64)

    def control(self, arm, t, yaw, fingers, speed):
        if self.method != "affine":
            return super().control(arm, t, yaw, fingers, speed)
        cur = math.atan2(arm[16], arm[15])
        d = np.r_[10 * (t - metric(arm[12:15])), wrap(yaw - cur)]
        cap = np.array([0.202, 0.202, 0.184, 0.081]) * speed
        want = np.clip(d * 0.82, -cap, cap)
        vel = np.zeros(4) if self.last_pose is None else increment(self.last_pose, arm)
        lag = feature(arm, vel, self.last_command)
        bias = np.r_[fingers, lag] @ self.coeff[4:]
        # Direct affine solve with the same command cap.
        u = ((want - bias) @ self.inverse).clip(-1.0, 1.0)
        self.last_command = np.r_[u, fingers].astype(np.float32)
        self.last_pose = arm.copy()
        return self.last_command


if __name__ == "__main__":
    fit()
