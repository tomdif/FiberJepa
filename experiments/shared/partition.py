"""Define a new source-episode holdout for pooled models before fitting.

Each split is a subset of the restricted archive. The initial feasibility
run and older specialists saw these sources, so never score them on this split.
"""

from __future__ import annotations

import numpy as np

from .data import check
from .develop import spec

RESERVE = 64
SEED = 155913


def partition(task, ep):
    split = spec(task)
    train = np.asarray(split["training"], dtype=np.int64)
    excluded = np.asarray(split["excluded_ids"], dtype=np.int64)
    check(split["task"] == task and split["prefix"] == ep.prefix, "Split provenance")
    check(len(np.unique(train)) == len(train) > RESERVE, "Duplicate source")
    check(np.array_equal(np.sort(train), np.setdiff1d(ep.train, excluded)), "Unaccounted split")
    check(
        not np.isin(train, np.r_[ep.val, ep.test, ep.audit, ep.study, ep.reserve, ep.extra]).any(),
        "Overlap",
    )
    check(not ep.ban[train].any(), "Public episode")
    shuffle = np.random.default_rng(SEED).permutation(np.sort(train))
    return np.sort(shuffle[RESERVE:]), shuffle[:RESERVE]


def training(task, ep):
    return partition(task, ep)[0]
