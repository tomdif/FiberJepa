"""Fit a common visual vocabulary on equally sampled training frames only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fiber.data import Archive

from .data import SIDE, TASKS, check, digest, rows_for, signature
from .partition import training
from .transcript import DOCS, emit

K = 24
SAMPLES = 192
SEED = 7614928
LEVELS = 32
STEPS = 48
PATH = DOCS / "palette.json"


def estimate(hist, k=K):
    """Split the most poorly represented colors, then refine weighted centroids."""
    present = np.flatnonzero(hist)
    points = np.stack(np.unravel_index(present, (LEVELS,) * 3), -1).astype(np.float64)
    points = points * (256 // LEVELS) + 0.5 * ((256 // LEVELS) - 1)
    mass = np.sqrt(hist[present].astype(np.float64))
    check(len(points) >= k, "Insufficient color variety")
    chosen = mass.argmax()
    centers = []
    nearest = np.full(len(points), np.inf)
    for _ in range(k):
        point = points[chosen]
        centers.append(point)
        nearest = np.minimum(nearest, ((points - point) ** 2).sum(-1))
        chosen = (nearest * mass**0.35).argmax()
    centers = np.stack(centers)
    for _ in range(STEPS):
        dist = ((points[:, None] - centers[None]) ** 2).sum(-1)
        label = dist.argmin(1)
        for j in range(k):
            group = label == j
            if group.any():
                centers[j] = np.average(points[group], 0, weights=mass[group])
    return np.round(centers, 4)


def fit():
    hist = np.zeros(LEVELS**3, dtype=np.int64)
    sources = {}
    rng = np.random.default_rng(SEED)
    for task in TASKS:
        with Archive(task) as db:
            ep = db.episodes
            r, _ = rows_for(ep, training(task, ep))
            take = np.sort(rng.choice(r, size=SAMPLES, replace=False))
            folder = Path("data")
            x = np.load(
                folder / f"{task}.rgb{SIDE}_{ep.prefix}.npy", mmap_mode="r", allow_pickle=False
            )
            sample = x[take]
            colors = sample.reshape(-1, 3).astype(np.int32) // (256 // LEVELS)
            counts = np.bincount(colors @ np.array([LEVELS**2, LEVELS, 1]), minlength=len(hist))
            hist += counts
            sources[task] = dict(
                frames=len(take),
                row_sha=signature(take),
                rgb_sha=signature(sample),
                histogram=signature(counts),
            )
    check(int(hist.sum()) == len(TASKS) * SAMPLES * SIDE**2, "Incomplete image population")
    return dict(
        source=digest(__file__),
        seed=SEED,
        levels=LEVELS,
        steps=STEPS,
        tasks=sources,
        centers=estimate(hist).tolist(),
        counts=signature(hist),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    emit(PATH, fit(), args.write)
