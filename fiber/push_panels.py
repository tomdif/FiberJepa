"""Targeted development and prospective holdout for the PushT contact experiment."""

import numpy as np

from .data import EVAL_SEEDS


def contact_study(db, d, n=None):
    e = db.episodes
    t = np.load("data/pusht.full.npy", mmap_mode="r")
    rows = []
    for index in e.study:
        valid = e.offsets[index] + np.arange(e.lengths[index] - d)
        if not len(valid):
            continue
        ok = np.isfinite(t[valid]).all(1) & np.isfinite(t[valid + d]).all(1)
        valid = valid[ok]
        if not len(valid):
            continue
        x, y = t[valid], t[valid + d]
        # Include subpixel contacts and large changes. Score a rigid object
        # edge, rather than the potentially stationary center of rotation.
        diff = y[:, 4:6] - x[:, 4:6]
        edge = y[:, 2:4] - x[:, 2:4] + 18 * np.stack([diff[:, 1], -diff[:, 0]], 1)
        score = np.square(edge).sum(1) + 650 * np.square(diff).sum(1)
        rows.append(valid[score.argmax()])
    return np.random.default_rng(501903).permutation(np.asarray(rows, dtype=int))[:n]


def prospective(e, d=25):
    assert e.task == "pusht" and d == 25
    keep = e.legacy_hold.copy()
    keep[np.r_[e.ep[e.sample("legacy")], e.val, e.test, e.reserve, e.study, e.audit, e.extra]] = (
        False
    )
    for offset in (25, 50, 75):
        possible = np.flatnonzero(e.left >= offset)
        for seed in EVAL_SEEDS:
            for count in [50, 100, 500] if offset == 25 else [50]:
                keep[e.ep[e.public(count, seed, offset, possible)]] = False
    keep[e.lengths <= d] = False
    idx = np.flatnonzero(keep)
    assert not e.train_mask[idx].any()
    rng = np.random.default_rng(79640)
    return np.sort(e.offsets[idx] + rng.integers(0, e.lengths[idx] - d))
