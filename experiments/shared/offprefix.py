"""Additional PushT sources beyond the entire pooled training prefix.

Do not use the confirmation portion to tune a model, threshold or schedule.
The previous specialist models used more data and are ineligible here.
"""

from __future__ import annotations

import numpy as np

from .data import check
from .develop import spec

SELECTION = 72138714
PRACTICE = 256
RESERVE = 2048


def panels(db):
    ep = db.episodes
    check(db.task == "pusht" and ep.prefix == 550000, "Prefix")
    pool = (ep.offsets >= ep.prefix) & ~ep.ban & (ep.lengths >= 31)
    removed = spec(db.task)
    for key in ("validation", "excluded_ids", "training"):
        pool[np.asarray(removed[key], dtype=int)] = False
    for k in ("train", "val", "test", "audit", "extra", "study", "reserve"):
        pool[getattr(ep, k)] = False
    for d in (25, 50, 75):
        for n in (50, 100, 500):
            for seed in (0, 1, 42):
                pool[ep.ep[ep.public(n, seed, d)]] = False
    choices = np.flatnonzero(pool)
    check(len(choices) >= PRACTICE + RESERVE, "Not enough source episodes")
    rng = np.random.default_rng(SELECTION)
    ids = rng.permutation(choices)[: PRACTICE + RESERVE]
    offset = rng.integers(0, ep.lengths[ids] - 25)
    rows = ep.offsets[ids] + offset
    check(
        np.array_equal(ep.ep[rows + 25], ids) and np.unique(ids).size == len(rows), "Unmatched rows"
    )
    return rows[:PRACTICE], rows[PRACTICE:], len(choices)
