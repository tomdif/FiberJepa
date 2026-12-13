"""Known changes to the simulator input, hidden from the RGB policy.

A case is paired across conditions. The evaluator records both commands and
effective inputs. The policy receives its own requests and ordinary images.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager

import numpy as np

from .transcript import DOCS, check, emit, sha
from .transfer import pool
from .turn_return import BATCH, BUDGET, GOAL, Arcs

FOLDER = DOCS / "response"
PRACTICE = ("nominal", "gain", "rotation")
CONDITIONS = (*PRACTICE, "shift")


def matrix(mode, i, t):
    """Return a right-acting 2 by 2 map. The unmodified simulator is downstream."""
    if mode not in CONDITIONS or not 0 <= t < BUDGET:
        raise ValueError("Invalid condition or time")
    v = 1 if i % 2 == 0 else -1
    if mode == "nominal":
        return np.eye(2)
    if mode == "gain":
        return np.diag([1 + 0.2 * v, 1 - 0.2 * v])
    angle = np.deg2rad(12 * v)
    if mode == "shift":
        # One abrupt, unannounced coupling change in the middle of a trajectory.
        a = 1 if t < 40 else -1
        angle *= a
        u = (1 if (i // 2) % 2 == 0 else -1) * a
        scale = np.diag([1 + 0.15 * u, 1 - 0.15 * u])
    else:
        scale = np.eye(2)
    c, s = np.cos(angle), np.sin(angle)
    return scale @ np.array([[c, s], [-s, c]])


def apply(actions, mode, i):
    return np.stack(
        [
            np.clip(np.asarray(u, dtype=float) @ matrix(mode, i, t), -1, 1)
            for t, u in enumerate(actions)
        ]
    )


def effective(r, mode):
    a = np.asarray(r["actions"], dtype="<f4").astype(float)
    u = apply(a, mode, r["episode"])
    return sha(u.astype("<f8").tobytes())


class Modified:
    def __init__(self, env):
        self.env = env

    def render(self):
        return self.env.render()

    def step(self, u):
        value = np.clip(np.asarray(u, dtype=float) @ matrix(self.mode, self.i, self.t), -1, 1)
        self.t += 1
        return self.env.step(value)


class Scenes:
    def __init__(self, db, mode):
        self.base = db
        self.mode = mode

    def __getattr__(self, k):
        return getattr(self.base, k)

    def configure(self, env, row, d, seed):
        self.base.configure(env.env, row, d, seed)
        env.mode = self.mode
        env.i = int(row) // (GOAL + 1)
        env.t = 0


@contextmanager
def altered(panel):
    with pool(panel, BATCH) as envs:
        yield [Modified(v) for v in envs]


def witness(db, modes):
    """Independently invert every perturbation and verify the full trajectory."""
    result = {}
    with pool(db.panel, 1) as envs:
        env = envs[0]
        for mode in modes:
            first = []
            maximum = 0.0
            for i, case in enumerate(db.source):
                path = np.asarray(case["path"])
                proposed = np.asarray(
                    [a @ np.linalg.inv(matrix(mode, i, t)) for t, a in enumerate(path)], dtype="<f4"
                )
                maximum = max(maximum, float(np.abs(proposed).max()))
                check(maximum <= 1, "Infeasible")
                db.configure(env, int(db.rows[i]), GOAL, 0)
                h = 0
                for j, u in enumerate(apply(proposed, mode, i), 1):
                    _, _, hit, stop, _ = env.step(u)
                    check(not stop, "Truncated")
                    if hit and not h:
                        h = j
                first.append(h)
            result[mode] = dict(first=first, solved=sum(t > 0 for t in first), maximum=maximum)
            print(mode, len(first), result[mode]["solved"], maximum, flush=True)
    return dict(source=db.digest, modes=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    emit(FOLDER / "practice-check.json", witness(Arcs("practice"), PRACTICE), args.write)
