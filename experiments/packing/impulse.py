"""Fit a finite impulse response for the wrist from the same offline play.

An alternative to recursively predicting the derivative of the predicted
position. The last k commands are known exactly within an open-loop burst.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import protocol as p

SOURCE = Path("data/multi")
HISTORY = 4
OUT = Path("benchmarks/packing/impulse.json")


def source(val):
    name = "cube-triple-play-v0" + ("-val" if val else "") + ".npz"
    import hashlib

    with (SOURCE / name).open("rb") as file:
        h = hashlib.file_digest(file, "sha256").hexdigest()
    p.check(h == json.loads(Path("configs/multi-data.json").read_text())[name], "Different play")
    return SOURCE / name, h


def data(val):
    path, h = source(val)
    with np.load(path, allow_pickle=False) as q:
        x = q["observations"][:, 12:17].astype(np.float64)
        a = q["actions"].astype(np.float64)
        terminal = q["terminals"].astype(bool)
    p.check(
        len(a) == len(x) == len(terminal)
        and np.array_equal(np.flatnonzero(terminal), np.arange(1000, len(x), 1001)),
        "Boundaries",
    )
    use = np.arange(len(x))
    use = use[(use % 1001 >= HISTORY - 1) & ~terminal]
    before = x[use]
    after = x[use + 1]
    rot = np.arctan2(
        after[:, 4] * before[:, 3] - after[:, 3] * before[:, 4],
        after[:, 3] * before[:, 3] + after[:, 4] * before[:, 4],
    )
    y = np.column_stack([after[:, :3] - before[:, :3], rot])
    z = np.column_stack([*(a[use - lag] for lag in range(HISTORY)), np.ones(len(use))])
    return z, y, h


def fit():
    train, target, h = data(False)
    weights = np.ones(len(train))
    for _ in range(6):
        weighted = train.T * weights
        beta = np.linalg.solve(weighted @ train + np.eye(train.shape[1]) * 0.02, weighted @ target)
        err = np.linalg.norm(target - train @ beta, axis=1)
        weights = 1.0 / (1.0 + (err / 0.018) ** 2)
    record = dict(train=len(train), source=h, count=beta.size, history=HISTORY, coef=beta.tolist())
    del train, target, weighted, err, weights
    x, y, key = data(True)
    error = x @ beta - y
    record.update(
        validation=len(x),
        validation_source=key,
        held_out_mm=100 * float(np.linalg.norm(error[:, :3], axis=1).mean()),
        held_out_rad=float(np.abs(error[:, 3]).mean()),
    )
    return record


def load():
    d = json.loads(OUT.read_text())
    b = np.asarray(d["coef"], np.float64)
    p.check(
        d["history"] == HISTORY
        and b.shape == (HISTORY * 5 + 1, 4)
        and np.isfinite(b).all()
        and np.linalg.cond(b[:4]) < 100,
        "Wrong finite response",
    )
    return b


def controller(n):
    """Keep the planner, caps and feedback objective identical to the other controls."""
    import math

    from fiber.multi.policy import metric, wrap

    from .control import Observation
    from .transport import Transport

    class FIR(Transport):
        def __init__(self):
            self.count = n
            self.visual = None
            self.reader = Observation()
            self.coef = load()
            self.size = self.coef.size
            self.inv = np.linalg.inv(self.coef[:4])
            self.weight_sha = p.digest(OUT)
            self.reset()

        def reset(self):
            super().reset()
            self.past = np.zeros((HISTORY - 1, 5), dtype=np.float32)

        def control(self, arm, t, yaw, fingers, speed):
            cur = math.atan2(arm[16], arm[15])
            cap = np.array([0.202, 0.202, 0.184, 0.081]) * speed
            desired = np.r_[10 * (t - metric(arm[12:15])), wrap(yaw - cur)]
            want = np.clip(0.82 * desired, -cap, cap)
            previous = np.r_[fingers, self.past.ravel(), 1.0]
            u = ((want - previous @ self.coef[4:]) @ self.inv).clip(-1, 1)
            return np.r_[u, fingers].astype(np.float32)

        def advance(self, u):
            d = np.r_[u, self.past.ravel(), 1.0] @ self.coef
            self.past[1:] = self.past[:-1].copy()
            self.past[0] = u
            return d

    return FIR()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--write", action="store_true")
    opt = a.parse_args()
    info = fit()
    if opt.write:
        with OUT.open("x") as f:
            f.write(json.dumps(info, indent=2, allow_nan=False) + "\n")
    np.testing.assert_allclose(load(), info["coef"], atol=1e-9, rtol=0)
    print({k: v for k, v in info.items() if k != "coef"})
