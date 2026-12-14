"""A label-level Euclidean comparison without choosing a two-dimensional projection."""

from __future__ import annotations

from itertools import permutations

import numpy as np

LABELS = ("slow", "slow steady", "normal", "normal steady", "fast", "fast steady")
PAIR = np.triu_indices(6, 1)
ORDERS = np.asarray(tuple(permutations(range(6))), np.int32)
REFS = dict(pace=np.repeat([20, 16, 12], 2), smooth=np.tile([0, 1], 3))


def parts(features):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 6 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected independent units, six conditions, and features")
    return x


def distances(features):
    """Unbiased squared class-mean distances with diagonal self terms removed."""
    x = parts(features)
    a, b = PAIR
    dx = x[:, a] - x[:, b]
    total = np.square(dx.sum(0)).sum(-1)
    diagonal = np.einsum("ijk,ijk->j", dx, dx)
    return (total - diagonal) / (len(x) * (len(x) - 1))


def matrix(values):
    if np.shape(values) != (15,):
        raise ValueError("Expected fifteen undirected edges")
    m = np.zeros((6, 6))
    m[PAIR] = values
    return m + m.T


def centered(x):
    d = np.asarray(x, float)
    q = d - d.mean(axis=-1, keepdims=True)
    lengths = np.linalg.norm(q, axis=-1, keepdims=True)
    if (lengths < 1e-20).any() or not np.isfinite(lengths).all():
        raise ValueError("Constant or invalid distance profile")
    return q / lengths


def compare(d1, d2):
    a, b = PAIR
    shuffled = matrix(d2)[ORDERS[:, a], ORDERS[:, b]]
    rho = centered(shuffled) @ centered(d1)
    exceed = int(np.sum(rho >= rho[0] - 1e-12))
    return dict(r=float(rho[0]), at_least=exceed, p=exceed / len(rho))


def holm(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected probabilities")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return None if norm == 0 else float(a @ b / norm)


def axes(features):
    x = parts(features).mean(0).reshape(3, 2, -1)
    smooth = x[:, 1] - x[:, 0]
    fast = x[2] - x[0]
    return dict(
        speed=cosine(*fast),
        smooth=[cosine(smooth[i], smooth[j]) for i, j in ((0, 1), (0, 2), (1, 2))],
        midpoint=[cosine(x[1, i] - x[0, i], x[2, i] - x[1, i]) for i in (0, 1)],
        between=cosine(fast.mean(0), smooth.mean(0)),
    )


def shapes(x):
    d = distances(x)
    reference = {k: compare(d, (t[PAIR[0]] - t[PAIR[1]]) ** 2) for k, t in REFS.items()}
    return dict(distances=d.tolist(), references=reference, cosines=axes(x))


def language(features):
    y = features["labels"]
    if not all((y == k).sum() == len(y) // 7 for k in range(7)):
        raise ValueError("Unbalanced requests")
    idx = np.stack([np.flatnonzero(y == k) for k in range(6)], axis=1)
    return dict(
        text=features["text"][idx], speech=features["audio"].astype(np.float64).mean(0)[idx]
    )


def motion(features):
    return {k: v.astype(np.float64).mean((1, 2)) for k, v in features.items()}


def base(groups):
    report = {k: shapes(x) for k, x in groups.items()}
    results = {}
    for a, b in (
        ("text", "speech"),
        ("text", "state"),
        ("speech", "state"),
        ("text", "action"),
        ("speech", "action"),
        ("action", "state"),
        ("speech", "state_arc"),
        ("text", "state_arc"),
    ):
        results[a + "_" + b] = compare(report[a]["distances"], report[b]["distances"])
    for key, adj in zip(
        ("text_speech", "text_state", "speech_state"),
        holm([r["p"] for r in list(results.values())[:3]]),
        strict=True,
    ):
        results[key]["adjusted"] = float(adj)
    return report, results
