"""Hold out a landmark and compare rigid alignment with a compositional translation."""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

from .command_geometry import PAIR, centered, compare, cosine, distances, parts

ORDERS = np.array(list(permutations(range(5))))


def rigid(source, target, query, orders=ORDERS):
    """Procrustes on the observed support. Never extrapolate an arbitrary null rotation.

    Compute the SVD in two small QR bases. Remove translation and use one
    global scale from visible landmarks only. Row zero uses the actual labels.
    """
    x, y, q = (np.asarray(t, dtype=np.float64) for t in (source, target, query))
    if x.shape[0] != 5 or y.shape[0] != 5 or x.shape[1:] != q.shape or x.ndim != 2 or y.ndim != 2:
        raise ValueError("Five source and destination landmarks and one query expected")
    if not all(np.isfinite(t).all() for t in (x, y, q)):
        raise ValueError("Invalid input")
    xm, ym = x.mean(0), y.mean(0)
    x = x - xm
    y = y - ym
    sx, sy = np.linalg.norm(x), np.linalg.norm(y)
    if min(sx, sy) < 1e-14:
        raise ValueError("Collapsed landmarks")
    ax, rx = np.linalg.qr(x.T)
    ay, ry = np.linalg.qr(y.T)
    u, s, vt = np.linalg.svd(rx @ ry.T[orders], full_matrices=False)
    keep = s > 1e-10 * s[:, :1]
    z = (((q - xm) @ ax) @ u) * keep
    return np.einsum("oi,oij->oj", z, vt) @ (ay.T * (sy / sx)) + ym


def translate(visible, k):
    """Use only the other five destination landmarks. Order them by label."""
    pace, smooth = divmod(k, 2)
    pts = np.zeros((6, visible.shape[-1]))
    pts[np.arange(6) != k] = visible
    base = pts[k ^ 1]
    others = pts.reshape(3, 2, -1)[np.arange(3) != pace]
    return base + (others[:, smooth] - others[:, 1 - smooth]).mean(0)


def nearest(z, test, k):
    d = np.linalg.norm(z[..., None, :] - test, axis=-1)
    # Split credit for exact ties. Keep the first minimizer for inspection.
    best = np.isclose(d, d.min(axis=-1, keepdims=True), rtol=1e-12, atol=1e-15)
    return d.argmin(-1), best[..., k] / best.sum(-1)


def missing(source, destination):
    """Source query and the visible landmarks come from A. Destination gallery comes from B."""
    x, y = parts(source), parts(destination)
    out = []
    for flip in (0, 1):
        i = np.arange(len(x)) % 2 == flip
        j = np.arange(len(y)) % 2 == flip
        a, b, g = x[i].mean(0), y[j].mean(0), y[~j].mean(0)
        for k in range(6):
            observed = np.arange(6) != k
            tx, ty = a[observed], b[observed]
            queries = rigid(tx, ty, a[k])
            picked, hit = nearest(queries, g, k)
            t = translate(ty, k)
            guess, ok = nearest(t, g, k)
            row = dict(
                half=flip,
                hidden=k,
                mapped=int(picked[0]),
                correct=float(hit[0]),
                shuffled=float(hit[1:].mean()),
                all_permutations=float(hit.mean()),
                translation=int(guess),
                translated=float(ok),
                support_distance=np.linalg.norm(queries[0] - g, axis=-1).tolist(),
            )
            if x.shape[-1] == y.shape[-1]:
                direct, direct_ok = nearest(a[k], g, k)
                row.update(direct=int(direct), direct_hit=float(direct_ok))
            out.append(row)
    return dict(
        details=out,
        **{
            k: float(np.mean([v[k] for v in out]))
            for k in ("correct", "shuffled", "all_permutations", "translated", "direct_hit")
            if k in out[0]
        },
    )


def disjoint(language):
    """Average over every shared division into complementary halves of the phrases."""
    x, y = (parts(language[k]) for k in ("text", "speech"))
    if len(x) % 2 or x.shape != y.shape:
        raise ValueError("Expected equal even counts")
    idx = np.array(list(combinations(range(len(x)), len(x) // 2)))

    def profiles(t):
        a, b = PAIR
        d = t[:, a] - t[:, b]
        w = np.zeros((len(idx), len(t)))
        w[np.arange(len(idx))[:, None], idx] = 1
        n = idx.shape[1]
        sums = (w @ d.reshape(len(t), -1)).reshape(len(idx), 15, -1)
        diagonal = w @ np.sum(d**2, axis=-1)
        return centered((np.sum(sums**2, axis=-1) - diagonal) / (n * (n - 1)))

    def collect(a, b):
        r = (a * b).sum(-1)
        return dict(mean=float(r.mean()), q10_median_q90=np.quantile(r, [0.1, 0.5, 0.9]).tolist())

    a, b = profiles(x), profiles(y)
    if any(
        np.intersect1d(i, j).size for i, j in zip(idx, idx[::-1], strict=True)
    ):
        raise RuntimeError("Non-complementary partitions")
    return dict(
        count=len(idx),
        same=collect(a, b),
        different=collect(a, b[::-1]),
        text_reliability=collect(a, a[::-1]),
        speech_reliability=collect(b, b[::-1]),
    )


def cross_set(old, fresh):
    return {
        a + "_" + b: compare(distances(x), distances(y))
        for a, x in old.items()
        for b, y in fresh.items()
    }


def offsets(a, b):
    """Do the two modalities physically point the same way in the unaligned coordinates?"""
    x = parts(a).mean(0).reshape(3, 2, -1)
    y = parts(b).mean(0).reshape(3, 2, -1)
    return dict(
        speed=cosine((x[2] - x[0]).mean(0), (y[2] - y[0]).mean(0)),
        steady=cosine((x[:, 1] - x[:, 0]).mean(0), (y[:, 1] - y[:, 0]).mean(0)),
        centered=cosine((x - x.mean((0, 1))).ravel(), (y - y.mean((0, 1))).ravel()),
    )
