"""A further input mismatch. The policy sees only its requests and the new images."""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np

from .arrangements import reset
from .combined_push import HOME, LENGTH, read_cases
from .transcript import check, emit, sha

FEASIBLE = HOME / "inverses.json"


@lru_cache
def matrix(phase):
    """Row-vector convention. Coefficients are exactly representable in binary."""
    sign = 1 if phase % 2 == 0 else -1
    matrix = np.array([[21, 3 * sign], [sign, 20]], dtype=np.float64) / 16
    if phase // 2:
        matrix = matrix[::-1, ::-1].copy()
    matrix.flags.writeable = False
    return matrix


def apply(requests, phase):
    """Do not use platform-dependent BLAS reductions in an input digest."""
    u = np.asarray(requests, dtype=np.float64)
    if phase is None:
        return u
    m = matrix(phase)
    return np.clip(u[..., :1] * m[0] + u[..., 1:] * m[1], -1, 1)


def inverse(row, i):
    m = matrix(i % 4)
    p, q = m[0]
    r, s = m[1]
    inv = np.array([[s, -q], [-r, p]]) / (p * s - q * r)
    check(np.max(np.abs(inv).sum(0)) < 1, "Feasible inverse")
    source = np.asarray(row["path"], dtype=np.float64)
    req = (source[:, :1] * inv[0] + source[:, 1:] * inv[1]).astype("<f4")
    check(np.abs(req).max() <= 1 and req.shape == (LENGTH, 2), "Solution bounds")
    actual = apply(req, i % 4)
    check(np.allclose(actual, source, atol=6e-8, rtol=0), "Inverse map")
    return req, actual


def evidence(rows, first):
    check(
        len(first) == len(rows) and all(type(t) is int and 0 <= t <= LENGTH for t in first),
        "Counts",
    )
    pairs = [inverse(r, i) for i, r in enumerate(rows)]
    return dict(
        matrices=[matrix(j).tolist() for j in range(4)],
        solutions=sha(np.stack([v[0] for v in pairs]).astype("<f4").tobytes()),
        effective=sha(np.stack([v[1] for v in pairs]).astype("<f8").tobytes()),
        reproduced=sum(int(t > 0) for t in first),
        same_first=sum(int(t == r["reached"]) for t, r in zip(first, rows, strict=True)),
        first=first,
    )


def verify(rows):
    from .transcript import read

    info = read(FEASIBLE)
    check(info == evidence(rows, info["first"]), "Calibration trial identity")
    return info


def run(offline, write):
    rows = read_cases()
    if offline:
        check(not write, "Need simulator")
        data = verify(rows)
    else:
        from .transfer import PUSH, pool, setup

        setup()
        first = []
        with pool(PUSH, 1) as envs:
            env = envs[0]
            for i, row in enumerate(rows):
                reset(env, row["seed"], np.asarray(row["initial"]), np.asarray(row["goal"]))
                check(sha(env.render().tobytes()) == row["frames"][0], "Reset")
                _, actual = inverse(row, i)
                reached = 0
                for t, a in enumerate(actual, 1):
                    _, _, hit, stop, _ = env.step(a)
                    check(not stop, "Truncated")
                    if hit and reached == 0:
                        reached = t
                first.append(reached)
        data = evidence(rows, first)
        emit(FEASIBLE, data, write)
    print(len(rows), data["reproduced"], data["same_first"], data["effective"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--write", action="store_true")
    run(**vars(p.parse_args()))
