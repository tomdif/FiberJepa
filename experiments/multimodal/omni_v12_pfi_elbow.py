"""Plan from the integral of torque using visual link directions.

The influence of the last few commands is still present in velocity. Fit
boundary terms together with the response to a long sum of commands.
At deployment a near-rest pulse is followed by passive settling, so both
boundary terms are small. No camera update occurs inside a 25-step pulse.
"""

from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_elbow import FOLDER, one, turn


def estimate(z, u, rng):
    # Random subpanels give a stability check on the linear estimate.
    idx = rng.choice(len(z), size=int(0.80 * len(z)), replace=False)
    z = z[idx]
    u = u[idx]
    y = np.unwrap(z, axis=1)
    v = np.diff(y, axis=1, prepend=y[:, :1])
    t = np.arange(3, 185, 3)
    end = t + 14
    smooth = np.stack([v[:, t], v[:, end]], 2)
    valid = np.max(abs(z[:, t[:, None] + np.arange(15), 1]), axis=2) < 2.43
    acc = np.pad(u.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    drive = acc[:, end] - acc[:, t]
    dv = smooth[:, :, 0] - smooth[:, :, 1]
    c = np.cos(z[:, :, 1:2]) * v
    b = np.concatenate([drive, dv, c[:, t] - c[:, end], u[:, t - 1] - u[:, end - 1]], axis=-1)
    x = b[valid]
    delta = (y[:, end] - y[:, t])[valid]
    coef = np.linalg.lstsq(x, delta, rcond=None)[0]
    return coef, np.std(x @ coef - delta, 0), len(delta)


def load(seed, variant):
    p = FOLDER / "motion.json"
    d = FOLDER / "measured.npz"
    m = read(p)
    assert (
        m["sha"] == file_digest(d) and file_digest(Path(__file__).with_name("omni_v12_elbow.py")) == m["code"]
    )
    with np.load(d) as z:
        coef, std, n = estimate(z["z"], z["u"], np.random.default_rng(seed))
    params = dict(
        fit=seed,
        coef=coef.tolist(),
        std=std.tolist(),
        n=n,
        measure=file_digest(p),
        source=file_digest(Path(__file__)),
    )
    f = FOLDER / f"gain_{seed}.json"
    if f.exists():
        assert read(f) == params
    else:
        save_json(f, params)
    print("impulse", np.round(coef[:2], 4), std, flush=True)
    return Integral(coef, variant), dict(sha=file_digest(f), replay=m["sha"])


def pulse(total):
    # Independent axes have different drag times, but both end at rest.
    shape = np.zeros((25, 2))
    for j in range(2):
        n = int(np.clip(np.ceil(abs(total[j])) + 3, 7, 23))
        ramp = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).clip(max=3) / 3.0
        shape[:n, j] = ramp / ramp.sum()
    return np.clip(shape * total, -1, 1).astype(np.float32)


class Integral:
    def __init__(self, coef, variant):
        self.inv = np.linalg.inv(coef[:2])
        self.variant = variant

    def reset(self, g):
        self.g = one(g)
        self.origin = None
        self.aim = None
        self.total = 0.0
        self.steps = 0
        self.tried = False

    def decide(self, x):
        obs = one(x)
        if self.origin is None:
            self.origin = obs
            self.aim = self.g.copy()
            if self.variant == "short":
                self.aim[0] = obs[0] + turn(self.g[0] - obs[0])
            self.q = obs.copy()
        else:
            # Choose the visual revolution most consistent with motor history.
            estimate = self.q[0] + self.total
            self.q = obs.copy()
            self.q[0] += 2 * np.pi * round((estimate - obs[0]) / (2 * np.pi))
        goal = self.aim.copy()
        if self.variant == "sweep" and self.steps >= 2 and not self.tried:
            raw = goal[0] - self.origin[0]
            if np.linalg.norm(goal - self.q) < 0.10 and abs(raw) > 0.4:
                self.aim[0] -= np.sign(raw) * 2 * np.pi
                goal = self.aim.copy()
                self.tried = True
        target = (goal - self.q) @ self.inv
        u = pulse(target)
        self.total = (u.sum(0) @ np.linalg.inv(self.inv))[0]
        self.steps += 1
        return u
