"""Prospective paired estimates. Keep the reused sample separate."""

from __future__ import annotations

import numpy as np

from experiments.replication.design import COUNT, GROUPS
from experiments.replication.statistics import size
from experiments.transfer.design import HOLD, SEEDS, STEPS
from experiments.transfer.records import require

from .design import BOOTSTRAP, DRAWS, PANELS, TESTS

LEVEL = 1.0 - 0.05 / len(TESTS)
LAST = STEPS - HOLD + 1


def compare(delta, draws):
    require(delta.shape == (GROUPS, COUNT, len(SEEDS)), "Unpaired data")
    means = 100.0 * delta.mean(axis=(1, 2))
    boots = means[draws].mean(axis=1)
    tail = (1 - LEVEL) / 2
    return dict(
        points=size(means.mean()),
        interval_pp=[size(v) for v in np.quantile(boots, [tail, 1 - tail])],
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
        pair_wins=int((means > 0).sum()),
        pair_ties=int((means == 0).sum()),
        pair_losses=int((means < 0).sum()),
        by_pair_pp=[size(v) for v in means],
        by_seed_pp=[size(v) for v in delta.mean(axis=(0, 1)) * 100.0],
    )


def describe(panel, entry, hold):
    """Expected axes are pair, start, checkpoint seed and controller."""
    arms = PANELS[panel]
    require(entry.shape == hold.shape == (GROUPS, COUNT, len(SEEDS), len(arms)), "Outcome shape")
    require(((entry == -1) | ((entry >= 1) & (entry <= STEPS))).all(), "Invalid first entry")
    require(
        ((hold == -1) | ((entry > 0) & (hold >= entry + HOLD - 1) & (hold <= STEPS))).all(),
        "Invalid sustained success",
    )
    ok = {arm: hold[..., i] > 0 for i, arm in enumerate(arms)}
    details = {}
    for i, arm in enumerate(arms):
        e, h, w = entry[..., i], hold[..., i], ok[arm]
        early = (e >= 1) & (e <= LAST)
        details[arm] = dict(
            n=w.size,
            solved=int(w.sum()),
            rate_pct=size(w.mean() * 100),
            never_entered=int((e < 0).sum()),
            entered_late=int((e > LAST).sum()),
            entered_by_16_without_hold=int((early & ~w).sum()),
            first_entry_counts=np.bincount(e[e > 0], minlength=STEPS + 1)[1:].tolist(),
            hold_counts=np.bincount(h[w], minlength=STEPS + 1)[1:].tolist(),
            by_seed=w.sum(axis=(0, 1)).tolist(),
            by_pair=w.sum(axis=(1, 2)).tolist(),
            by_number_of_fits_solving=np.bincount(
                w.sum(-1).ravel(), minlength=len(SEEDS) + 1
            ).tolist(),
            mean_commands_capped=size(np.where(w, h, STEPS).mean()),
        )
    result = dict(
        panel=panel,
        trials=entry.size,
        pairs=GROUPS,
        distinct_starts=GROUPS * COUNT,
        fits=list(SEEDS),
        arms=details,
    )
    if panel == "fresh":
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
        draws = rng.integers(GROUPS, size=(DRAWS, GROUPS))
        result.update(
            bootstrap=dict(
                unit="shape and camera pair",
                seed=BOOTSTRAP,
                resamples=DRAWS,
                level=LEVEL,
                n_tests=len(TESTS),
            ),
            contrasts=[
                dict(left=a, right=b, **compare(ok[a].astype(int) - ok[b].astype(int), draws))
                for a, b in TESTS
            ],
        )
    return result
