"""Apply exactly one development alignment on two held-out full galleries.

Only sufficient statistics for the maps, anonymous scores and candidate ranks
are published. Observation vectors are kept in scratch/independent.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import independent_export as exp
from . import independent_fit as fit
from .download import digest
from .robot_data import ensure, store

DEST = fit.ROOT / "align"
VIEWS = ("orthogonal", "rotation", "direct", "shuffled", "single")
PAIRS = (
    ("text", "rgb"),
    ("text_same", "rgb"),
    ("audio", "rgb"),
    ("audio_same", "rgb"),
    ("text", "audio"),
    ("text_same", "audio_same"),
    ("text", "audio_same"),
    ("text_same", "audio"),
)
NULL_SEED = 4769311
BLOCK = 512


def comparisons():
    for j, seed in enumerate(fit.SEEDS):
        for a, b in PAIRS:
            yield f"{a}_{seed}", f"{b}_{seed}"
        for k in fit.KINDS:
            yield f"{k}_{seed}", f"{k}_{fit.SEEDS[(j + 1) % len(fit.SEEDS)]}"


def inputs(name, part, spec):
    path = exp.CACHE / part / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    ensure(
        meta["source"] == digest(exp.LOCK)
        and meta["model"] == spec["fits"][name]["model"]
        and meta["part"] == part
        and meta["file"] == digest(path),
        "Different private scene summaries",
    )
    with np.load(path, allow_pickle=False) as f:
        x, y = f["mean"], f["first"]
    ensure(
        x.shape == y.shape == (exp.SIZES[part], fit.CFG.latent)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Missing encoded scene",
    )
    return x, y


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    ensure(norm.min() > 1e-12, "Cannot normalize a collapsed scene")
    return x / norm


def derangement(n):
    ensure(n >= 2, "At least two alignment anchors")
    rng = np.random.default_rng(NULL_SEED)
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def maps(xy, null):
    u, s, vt = np.linalg.svd(xy)
    q = u @ vt
    sign = np.ones(len(s))
    if np.linalg.det(q) < 0:
        sign[-1] = -1
    r = (u * sign) @ vt
    a, _, b = np.linalg.svd(null)
    return q, r, np.eye(len(s)), a @ b


def align(x, y):
    """Least-squares map for row vectors on the centered unit spheres."""
    ensure(x.shape == y.shape and x.ndim == 2 and len(x) > x.shape[1], "Incorrect anchors")
    mx, my = x.mean(0), y.mean(0)
    a, b = unit(x - mx), unit(y - my)
    cross = a.T @ b
    shuffled = a.T @ b[derangement(len(b))]
    projections = np.stack(maps(cross, shuffled))
    return dict(
        means=np.stack((mx, my)),
        matrices=projections,
        cross=cross,
        shuffled=shuffled,
        development=np.einsum("kij,ij->k", projections, cross) / len(x),
    )


def distances(a, b):
    """Exact sufficient statistics over all distinct unordered Euclidean distances."""
    n = len(a)
    sums = np.zeros(5)
    for i in range(0, n, BLOCK):
        r = slice(i, min(n, i + BLOCK))

        def measured(z):
            gram = z[r] @ z.T
            gram[np.arange(len(gram)), np.arange(len(gram)) + i] = 1
            return np.sqrt(np.maximum(2 - 2 * gram, 0))

        x, y = measured(a), measured(b)
        sums += np.array([x.sum(), y.sum(), np.square(x).sum(), (x * y).sum(), np.square(y).sum()])
    return sums / 2


def shape(stats, n):
    m = n * (n - 1) / 2
    a, b, x, y, z = stats
    denom = (x - a * a / m) * (z - b * b / m)
    ensure(denom > 0, "Constant distances")
    corr = (y - a * b / m) / np.sqrt(denom)
    return dict(
        pearson=float(corr), pairs=int(m), distance_rmse=float(np.sqrt(max(0, (x + z - 2 * y) / m)))
    )


def spectrum(x):
    xc = x - x.mean(0)
    return np.linalg.eigvalsh(xc.T @ xc / (len(x) - 1))[::-1]


def score(a, b):
    """Keep exact rank/tie counts in both directions, without a quadratic output file."""
    n = len(a)
    diag = np.sum(a * b, axis=1)
    counts = np.zeros((n, 2, 2), dtype=np.int32)
    for i in range(0, n, BLOCK):
        sl = slice(i, min(i + BLOCK, n))
        sim = a[sl] @ b.T
        # Ignore floating-point ordering at roundoff scale, including self products.
        forward = sim - diag[sl, None]
        backward = sim - diag[None, :]
        counts[sl, 0, 0] = (forward > 1e-12).sum(1)
        counts[sl, 0, 1] = (np.abs(forward) <= 1e-12).sum(1)
        counts[:, 1, 0] += (backward > 1e-12).sum(0).astype(np.int32)
        counts[:, 1, 1] += (np.abs(backward) <= 1e-12).sum(0).astype(np.int32)
    ensure((counts[:, :, 1] > 0).all(), "Missing correct match")
    return diag, counts


def evaluate(left, right, params):
    """Reuse the means and maps fixed on development scenes even for single descriptions."""
    a, b = left[0], right[0]
    mx, my = params["means"]
    x, y = unit(a - mx), unit(b - my)
    result = dict(spectrum=np.stack([spectrum(a), spectrum(b)]), distance=distances(x, y))
    evaluations = [score(x @ q, y) for q in params["matrices"]]
    evaluations.append(score(unit(left[1] - mx) @ params["matrices"][0], unit(right[1] - my)))
    result["cosine"], result["rank"] = [np.stack(z) for z in zip(*evaluations, strict=True)]
    return result


def run():
    spec = exp.verify()
    dev = {k: inputs(k, "dev", spec)[0] for k in spec["fits"]}
    for a, b in comparisons():
        key = a + "__" + b
        fit_path = DEST / "dev" / (key + ".npz")
        record = align(dev[a], dev[b])
        store(fit_path, **record)
        sha = {"dev": digest(fit_path)}
        for part in exp.PARTS[1:]:
            data = evaluate(inputs(a, part, spec), inputs(b, part, spec), record)
            path = DEST / part / (key + ".npz")
            store(path, **data)
            sha[part] = digest(path)
        receipt = dict(left=a, right=b, lock=digest(exp.LOCK), conditions=VIEWS, results=sha)
        (DEST / (key + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
        print(key, "complete", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
