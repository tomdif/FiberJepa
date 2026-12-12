"""Paired PAARBench summaries with repetitions nested inside source episodes."""

from __future__ import annotations

import numpy as np

from .references import METHODS, PANELS, REF, baseline, cases, verify
from .registry import sha

DRAWS = 20000
SEED = 492317
REF_HASH = "a9b3f659f26ad24583fad2430a3d4756776218895b128101d863d6f6015c7bff"


def num(x):
    return round(float(x), 6)


def clustered(episodes, diffs, groups, keep=None, n=DRAWS, seed=SEED):
    """Bootstrap shape means. Each input row is one scheduled case.

    Average over fits BEFORE input. Preserve repeated cases and different
    offsets from a source. A resample can contain a variable number of draws
    but each shape still has the same influence.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    if keep is None:
        keep = np.ones(len(episodes), bool)
    estimates, samples = [], []
    for shape in dict.fromkeys(groups):
        group = (groups == shape) & keep
        verify(group.any(), "No observations for this shape")
        _, index, counts = np.unique(episodes[group], return_inverse=True, return_counts=True)
        total = np.zeros((len(counts), diffs.shape[-1]))
        np.add.at(total, index, diffs[group])
        estimates.append(total.sum(0) / counts.sum())
        draws = rng.integers(len(counts), size=(n, len(counts)))
        # Limit the temporary tensor when calculating many contrasts.
        dist = np.empty((n, diffs.shape[-1]))
        for offset in range(0, n, 500):
            block = draws[offset : offset + 500]
            dist[offset : offset + len(block)] = total[block].sum(1) / counts[block].sum(1)[:, None]
        samples.append(dist)
    theta = np.mean(estimates, axis=0)
    low, high = np.quantile(np.mean(samples, axis=0), [0.025, 0.975], axis=0)
    return [
        {"change_pp": num(100 * a), "interval_pp": [num(100 * b), num(100 * c)]}
        for a, b, c in zip(theta, low, high, strict=True)
    ]


def summary(first):
    first = np.asarray(first)
    return {
        "n": int(first.size),
        "hits": int((first > 0).sum()),
        "by_25": int(((first > 0) & (first <= 25)).sum()),
        "success_pct": num((first > 0).mean() * 100),
        "curve": [int(((first > 0) & (first <= k)).sum()) for k in range(5, 101, 5)],
    }


def compare(panel, first):
    """First-hit matrix (scheduled draws, fitted models), with 0 for no hit."""
    verify(sha(REF) == REF_HASH, "Run the upstream extractor from the pinned checkout")
    reference = baseline(panel)
    keys = cases(panel)
    verify(
        first.ndim == 2 and len(keys) == len(first) and np.isin(first, np.arange(0, 101, 5)).all(),
        "Dimensions or time",
    )
    shapes = np.array([k[1] for k in keys])
    episodes = np.array([k[5] for k in keys])
    cohorts = np.array([k[2] for k in keys])
    shared = np.array([k[7] for k in keys], bool)
    stats = dict(
        all=summary(first),
        by_fit=[summary(x) for x in first.T],
        by_shape={s: summary(first[shapes == s]) for s in PANELS[panel]},
        by_cohort={str(k): summary(first[cohorts == k]) for k in np.unique(cohorts)},
        upstream={m: summary(reference[m]) for m in METHODS},
    )
    stats["design"] = {
        s: dict(
            scheduled=int((shapes == s).sum()),
            segments=len({(k[5], k[6]) for k in keys if k[1] == s}),
            source_episodes=len(set(episodes[shapes == s])),
            shared_episode_draws=int(shared[shapes == s].sum()) if panel != "pushobj_shift" else 0,
        )
        for s in PANELS[panel]
    }
    a = (first > 0).mean(1)
    comparisons = ("frozen", "adajepa_v2")
    delta = a[:, None] - np.stack([reference[m] > 0 for m in comparisons], axis=1)
    scores = clustered(episodes, delta, shapes)
    stats["paired"] = {
        m: dict(
            **record,
            cases_higher=int((x > 0).sum()),
            cases_lower=int((x < 0).sum()),
            cases_equal=int((x == 0).sum()),
        )
        for m, record, x in zip(comparisons, scores, delta.T, strict=True)
    }
    if panel != "pushobj_shift":
        subset = clustered(episodes, delta, shapes, ~shared)
        stats["excluding_selection_episodes"] = dict(
            all=summary(first[~shared]),
            by_shape={s: summary(first[(shapes == s) & ~shared]) for s in PANELS[panel]},
            paired=dict(zip(comparisons, subset, strict=True)),
        )
    return stats
