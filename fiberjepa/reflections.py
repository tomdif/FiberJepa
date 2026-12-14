"""Learn reversible events from pairs of embeddings; plan by meeting in latent space."""

from __future__ import annotations

import numpy as np


def fit(before, after, event, count, *, method="reflection", rtol=1.0e-8):
    """Least-assumption involution on the observed change span.

    If y=xR, R=R.T and R^2=I, the rows y-x belong to the -1
    eigenspace. Reflect their span and leave every other direction
    unchanged. This is an inductive bias, not a property of general
    dynamics. The other two fits use the same endpoint pairs.
    """
    x = np.asarray(before, dtype=np.float64)
    y = np.asarray(after, dtype=np.float64)
    ids = np.asarray(event)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or y.shape != x.shape
        or ids.shape != (len(x),)
        or not np.issubdtype(ids.dtype, np.integer)
        or type(count) is not int
        or count < 1
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or ids.min() < 0
        or ids.max() >= count
        or method not in ("reflection", "orthogonal", "linear")
        or not 0 < rtol < 1
    ):
        raise ValueError("Invalid pairs or event labels")
    eye = np.eye(x.shape[1])
    matrices = np.tile(eye, (count, 1, 1))
    ranks = np.zeros(count, dtype=np.int64)
    for i in range(count):
        a, b = x[ids == i], y[ids == i]
        if not len(a):
            continue
        _, s, v = np.linalg.svd(b - a, full_matrices=False)
        ranks[i] = int((s > rtol * max(1.0, s[0])).sum())
        if method == "reflection":
            dirs = v[: ranks[i]]
            matrices[i] = eye - 2 * dirs.T @ dirs
        elif method == "orthogonal":
            u, _, vt = np.linalg.svd(a.T @ b)
            matrices[i] = u @ vt
        else:
            # Least-squares displacement with an identity prior off span.
            matrices[i] = eye + np.linalg.lstsq(a, b - a, rcond=rtol)[0]
    return matrices, ranks


def diagnostics(mats):
    """Worst deviations from an orthogonal, commuting family of involutions."""
    a = np.asarray(mats, dtype=np.float64)
    if a.ndim != 3 or a.shape[1] != a.shape[2] or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty collection of square matrices")
    eye = np.eye(a.shape[-1])

    def worst(z):
        return float(np.linalg.norm(z, axis=(-1, -2)).max())

    return dict(
        square=worst(a @ a - eye),
        orthogonal=worst(a @ a.swapaxes(1, 2) - eye),
        commutator=max(worst(a @ x - x @ a) for x in a),
    )


def subsets(x, m):
    """Apply each operator zero or one times in index order."""
    a = x[None]
    for t in m:
        a = np.concatenate([a, a @ t])
    return a


def solve(mats, start, goal, *, tolerance=1.0e-6):
    """Return a short exactly verified subset for commuting reflections.

    Project onto a deterministic key for candidate lookup, then compare the
    whole vector. Each side costs O(2^(n/2)). Search is exponential in the
    number of actions and is intentionally bounded. No binary state or
    explicit change mask is required.
    """
    x, y = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    a = np.asarray(mats, dtype=float)
    if (
        x.ndim != 1
        or y.shape != x.shape
        or len(x) == 0
        or a.ndim != 3
        or a.shape[1:] != (len(x), len(x))
        or not 0 < len(a) <= 32
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(a).all()
        or not 0 < tolerance < 1
    ):
        raise ValueError("Expected compatible embeddings and operators")
    if np.linalg.norm(x - y) <= tolerance:
        return ()
    k = len(a) // 2
    l, r = subsets(x, a[:k]), subsets(y, a[k:][::-1])
    # Projection is only an index. Candidate equality is checked in every dimension.
    v = np.random.default_rng(7142).standard_normal(len(x))
    v /= np.linalg.norm(v)
    left, right = l @ v, r @ v
    order = np.argsort(right, kind="stable")
    values = right[order]
    lo = np.searchsorted(values, left - tolerance)
    hi = np.searchsorted(values, left + tolerance, side="right")
    best = None
    for i in np.flatnonzero(hi > lo):
        one = tuple(j for j in range(k) if (int(i) >> j) & 1)
        if best is not None and len(one) > len(best):
            continue
        for h in order[lo[i] : hi[i]]:
            if best is not None and len(one) + int(h).bit_count() > len(best):
                continue
            if np.linalg.norm(l[i] - r[h]) > tolerance:
                continue
            two = tuple(j for j in range(k, len(a)) if (int(h) >> (len(a) - 1 - j)) & 1)
            plan = one + two
            if best is not None and (len(plan), plan) >= (len(best), best):
                continue
            u = x
            for j in plan:
                u = u @ a[j]
            if np.linalg.norm(u - y) <= tolerance:
                best = plan
    return best
