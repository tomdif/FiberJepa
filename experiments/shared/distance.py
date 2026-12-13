"""Longer pushes beyond the archive prefix, with separate reset families.

This sampler excludes the entire earlier development and confirmation draws.
Only the development panel is passed to the exploratory runner.
"""

from __future__ import annotations

import numpy as np

from .transcript import DOCS, check, read, sha

SEED = 585681513
OFFSET = 75
LIMIT = 90
DEV = 128
HOLD = 1024
BLOCKS = 16


def choose(ep, possible, family, old):
    rng = np.random.default_rng(SEED)
    count = np.bincount(family[possible], minlength=family.max() + 1)
    accepted = np.intersect1d(np.flatnonzero(count >= DEV // BLOCKS), np.unique(family[old]))
    check(len(accepted) >= BLOCKS, "Insufficient development families")
    selected = rng.permutation(accepted)[:BLOCKS]
    dev = np.concatenate(
        [
            rng.permutation(np.flatnonzero((family == i) & possible))[: DEV // BLOCKS]
            for i in selected
        ]
    )
    pool = np.flatnonzero(possible & ~np.isin(family, selected))
    check(len(pool) >= HOLD, "Too few new cases")
    unseen = rng.permutation(pool)[:HOLD]
    both = np.r_[dev, unseen]
    rows = ep.offsets[both] + rng.integers(0, ep.lengths[both] - OFFSET)
    check(
        np.array_equal(ep.ep[rows + OFFSET], both) and np.unique(both).size == DEV + HOLD, "Source"
    )
    check(not np.intersect1d(family[dev], family[unseen]).size, "Long-family overlap")
    return rows[:DEV], rows[DEV:]


def panels(db):
    from .families import families
    from .offprefix import panels as prior
    from .partition import partition
    from .strain import source

    check(db.task == "pusht", "Push archive")
    ep = db.episodes
    dev, test, _ = prior(db)
    obs = db._f["state"][:][ep.offsets]
    check(
        sha(obs.tobytes()) == read(DOCS / "families.json")["pusht"]["initial_sha256"], "Family keys"
    )
    family, _ = families(obs)
    train, hold = partition(db.task, ep)
    possible = source(db) & (ep.lengths > OFFSET)
    possible[ep.ep[np.r_[dev, test]]] = False
    possible[np.isin(family, family[train])] = False
    first, last = choose(ep, possible, family, ep.ep[dev])
    ids = ep.ep[np.r_[first, last]]
    check(not np.intersect1d(ids, np.r_[train, hold, ep.ep[dev], ep.ep[test]]).size, "Overlap")
    return first, last, family
