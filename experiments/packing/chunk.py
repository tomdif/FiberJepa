"""Precompute an eight-action command sequence using only the current observation."""

from __future__ import annotations

import math

import numpy as np

from . import protocol as p
from . import trial

SIZE = 8
METHODS = {
    "fiber": ("fiber", "network"),
    "state": ("state", "network"),
    "gain": ("linear", "gain"),
    "inverse": ("fiber", "gain"),
    "forward": ("linear", "network"),
    "affine": ("affine", "affine"),
    "fir": ("fir", "fir"),
    "repeat": ("fiber", "repeat"),
}


def body(x, j):
    obj = x[19:].reshape(-1, 9)[j]
    angle = 4 * np.arctan2(obj[8], obj[7])
    return np.r_[x[:19], obj[:3], np.cos(angle), np.sin(angle)].astype(np.float32)


def advance(x, d):
    """Kinematic local forecast with all other sensor values last observed."""
    z = x.copy()
    z[12:15] += d[:3]
    c, s = math.cos(d[3]), math.sin(d[3])
    z[15], z[16] = x[15] * c - x[16] * s, x[16] * c + x[15] * s
    return z


def lag(model, x):
    last = model.last_pose
    v = np.zeros(4)
    if last is not None:
        v[:3] = x[12:15] - last[12:15]
        v[3] = np.arctan2(x[16] * last[15] - x[15] * last[16], x[15] * last[15] + x[16] * last[16])
    return np.r_[x[6:12], x[15:19], v, model.previous, 1.0]


class Chunk:
    """Stateful planner with no environment handle, clock or lookup table of future observations."""

    def __init__(self, n, method):
        p.check(method in METHODS, "Unknown forecast")
        self.name = method
        mode, self.forward = METHODS[method]
        from . import impulse

        self.ctrl = impulse.controller(n) if mode == "fir" else trial.build(mode, n)
        if self.forward == "gain":
            self.kernel = self.ctrl.net.kernel.cpu().numpy()
        self.reset()

    def reset(self):
        self.ctrl.reset()
        self.last_observation = None

    def __call__(self, x, goal):
        # Copy inputs before planning. The next real observation is consumed
        # only in the next invocation. Reserve new object decisions for it.
        import torch

        c = self.ctrl
        x = x.copy()
        goal = goal.copy()
        if self.forward == "affine":
            # A forecast error accumulated since the last observation is
            # not the velocity of the final command. Re-anchor the first
            # derivative to motion measured across the entire interval.
            b = self.last_observation
            if b is not None:
                turn = np.arctan2(x[16] * b[15] - x[15] * b[16], x[15] * b[15] + x[16] * b[16])
                d = np.r_[x[12:15] - b[12:15], turn] / SIZE
                c.last_pose = advance(x[:19], -d).astype(np.float32)
            self.last_observation = x[:19].copy()
        z = None
        actions = []
        selected = []
        missed = []
        forecast = []
        for i in range(SIZE):
            if i and (c.stage == "observe" or self.forward == "repeat"):
                u = actions[0] if self.forward == "repeat" else np.zeros(5, dtype=np.float32)
                c.i += 1
                c.duration += 1
            else:
                aux = lag(c, x[:19].astype(np.float32)) if self.forward == "affine" else None
                u = np.clip(c(x, goal), -1, 1).astype(np.float32)
                if self.forward == "network":
                    if z is None:
                        z = torch.from_numpy(body(x, c.block))
                    with torch.no_grad():
                        z, _ = c.net.step(z, torch.from_numpy(u))
                    x[:19] = z[:19].numpy()
                elif self.forward == "affine":
                    x = advance(x, np.r_[u, aux] @ c.coef)
                elif self.forward == "gain":
                    x = advance(x, u[:4] @ self.kernel)
            if self.forward == "fir":
                x = advance(x, c.advance(u))
            actions.append(u)
            selected.append((trial.STAGES.index(c.stage), c.block))
            missed.append(c.grasp_misses)
            forecast.append(x[12:19].copy())
        return (
            np.stack(actions),
            np.asarray(selected, np.uint8),
            np.asarray(missed),
            np.asarray(forecast, dtype=np.float32),
        )


def episode(env, n, g, t, i, split, planner):
    seed = p.seed_for(g, t, i, split)
    x, goal = p.reset(env, n, seed, t)
    init = x.copy()
    planner.reset()
    arrays = []
    served = 0
    inputs = []
    for _ in range(0, p.CAP[n], SIZE):
        inputs.append(x.copy())
        u, k, m, f = planner(x.copy(), goal.copy())
        p.check(
            u.shape == (SIZE, 5) and np.isfinite(u).all() and abs(u).max() <= 1, "Invalid chunk"
        )
        arrays.append((u, k, m, f))
        for a in u:
            x, ok, stop = p.step(env, a)
            served += 1
            if stop:
                break
        if stop:
            break
    p.check(stop and (ok or served == p.CAP[n]), "Invalid termination")
    u, k, m, f = [np.concatenate(items) for items in zip(*arrays, strict=True)]
    log = planner.ctrl.log
    moves = np.asarray(
        [
            [
                r["step"],
                r["block"],
                int(r["temporary"]),
                *r["source"],
                *r["dest"],
                r["yaw"],
                r["leave"],
            ]
            for r in log
        ],
        np.float64,
    )
    return dict(
        seed=seed,
        initial=init,
        goal=goal,
        end=x,
        solved=ok,
        length=served,
        misses=m[served - 1],
        actions=u[:served],
        selection=k[:served],
        moves=moves,
        n_moves=len(moves),
        queries=len(inputs),
        inputs=np.stack(inputs),
        chunks=u.reshape(-1, SIZE, 5),
        prediction=f.reshape(-1, SIZE, 7),
    )
