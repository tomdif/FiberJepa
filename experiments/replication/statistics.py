"""Standardized measurements for the prospective transfer replication."""

from __future__ import annotations

import numpy as np

from experiments.transfer.design import METHODS, SEEDS, STEPS
from experiments.transfer.records import require

from .design import BOOTSTRAP, COUNT, DRAWS, GROUPS, MODES, TESTS

SHAPE = (GROUPS, COUNT, len(SEEDS), len(MODES), len(METHODS))
LEVEL = 1 - 0.05 / len(TESTS)


def size(value):
    return round(float(value), 6)


def describe(entry, hit):
    """Input dimensions are shape/view, start, fit, preprocessing and planner."""
    require(entry.shape == SHAPE and hit.shape == SHAPE, "Outcome matrix")
    require(((entry == -1) | ((entry >= 1) & (entry <= STEPS))).all(), "Invalid entry time")
    require(
        ((hit == -1) | ((entry > 0) & (hit >= entry + 9) & (hit <= STEPS))).all(),
        "Invalid hold time",
    )
    results = {}
    all_success = hit > 0
    for k, mode in enumerate(MODES):
        results[mode] = {}
        for l, arm in enumerate(METHODS):
            w = all_success[..., k, l]
            e = entry[..., k, l]
            early = (e > 0) & (e <= 16)
            results[mode][arm] = dict(
                n=w.size,
                solved=int(w.sum()),
                rate_pct=size(100 * w.mean()),
                entered=int((e > 0).sum()),
                entered_by_16=int(early.sum()),
                entered_by_16_without_hold=int((early & ~w).sum()),
                by_seed=w.sum(axis=(0, 1)).tolist(),
                by_pair=w.sum(axis=(1, 2)).tolist(),
                mean_commands_capped=size(np.where(w, hit[..., k, l], STEPS).mean()),
            )
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
    draws = rng.integers(GROUPS, size=(DRAWS, GROUPS))
    contrasts = []
    for a, x, b, y in TESTS:
        delta = all_success[..., MODES.index(a), METHODS.index(x)].astype(int) - all_success[
            ..., MODES.index(b), METHODS.index(y)
        ].astype(int)
        contrasts.append(dict(left=f"{a}_{x}", right=f"{b}_{y}", **compare(delta, draws)))
    return dict(
        trials=entry.size,
        pairs=GROUPS,
        distinct_starts=GROUPS * COUNT,
        fits=list(SEEDS),
        arms=results,
        contrasts=contrasts,
        bootstrap=dict(
            unit="shape and camera pair",
            resamples=DRAWS,
            seed=BOOTSTRAP,
            level=LEVEL,
            n_tests=len(TESTS),
        ),
    )


def compare(delta, draws):
    require(delta.shape == (GROUPS, COUNT, len(SEEDS)), "Keep the pairs intact")
    points = delta.mean(axis=(1, 2)) * 100
    boots = points[draws].mean(1)
    p = (1 - LEVEL) / 2
    return dict(
        points=size(points.mean()),
        interval_pp=[size(q) for q in np.quantile(boots, [p, 1 - p])],
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
        pair_wins=int((points > 0).sum()),
        pair_ties=int((points == 0).sum()),
        pair_losses=int((points < 0).sum()),
        by_pair_pp=[size(t) for t in points],
    )
