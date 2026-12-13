"""Known changes to the simulator input, hidden from the RGB policy.

A case is paired across conditions. The evaluator records both commands and
effective inputs. The policy receives its own requests and ordinary images.
"""

from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from decimal import Context, Decimal
from functools import lru_cache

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
    sign = v
    if mode == "shift":
        # One abrupt, unannounced coupling change in the middle of a trajectory.
        a = 1 if t < 40 else -1
        sign *= a
        u = (1 if (i // 2) % 2 == 0 else -1) * a
        scale = np.diag([1 + 0.15 * u, 1 - 0.15 * u])
    else:
        scale = np.eye(2)
    # Pin the binary64 cosine and sine of 12 degrees used for the recordings.
    c = float.fromhex("0x1.f4cfc327a0080p-1")
    s = sign * float.fromhex("0x1.a9cd9ac4258f6p-3")
    return scale @ np.array([[c, s], [-s, c]])


@lru_cache(maxsize=16)
def coefficients(mode, phase, switched):
    # Index and time are evaluator-only. They have just 4 x 2 settings.
    a, b = matrix(mode, phase, 40 if switched else 0)
    return tuple(map(float, (*a, *b)))


@lru_cache(maxsize=32)
def exact(value):
    return Decimal.from_float(value)


def portable_fma(y, b, a):
    """Exactly one rounding for y*b+a, for a bounded binary32 request y.

    The simulation host's two-term BLAS dot product rounds the first
    product, then fuses the second multiply and add. Some BLAS libraries
    round both products first. The binary32 inputs and these binary64
    coefficients need fewer than 256 decimal places for an exact sum.
    """
    return float(
        Decimal.from_float(y).fma(exact(b), Decimal.from_float(a), context=Context(prec=256))
    )


def transform(u, mode, i, t):
    if not 0 <= t < BUDGET:
        raise ValueError("Invalid action index")
    a, b, c, d = coefficients(mode, i % 4, t >= 40)
    x, y = map(float, u)
    fma = getattr(math, "fma", portable_fma)
    if mode in ("nominal", "gain"):
        left, right = x * a + y * c, x * b + y * d
    else:
        left, right = fma(y, c, x * a), fma(y, d, x * b)
    return np.array((min(max(left, -1.0), 1.0), min(max(right, -1.0), 1.0)), dtype=np.float64)


def apply(actions, mode, i):
    return np.stack([transform(u, mode, i, t) for t, u in enumerate(actions)])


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
        value = transform(u, self.mode, self.i, self.t)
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
