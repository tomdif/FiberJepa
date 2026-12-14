"""Physics-free checks for the frozen long-horizon comparisons."""

import numpy as np
import pytest

from experiments.packing import dense, layouts, trial
from experiments.packing import protocol as p


def test_split_and_design_identity():
    assert trial.verify() == dense.plan()["prior"]
    assert len(dense.verify()) == 64
    seeds = [
        p.seed_for(g, t, i, s)
        for s in ("evaluation", "development", "replication")
        for g in p.GROUPS
        for t in range(1, 6)
        for i in range(10)
    ]
    assert len(set(seeds)) == 1200
    with pytest.raises(ValueError):
        p.seed_for(42, 1, 11)


@pytest.mark.parametrize("n", layouts.SIZES)
def test_no_match_even_at_the_jitter_limit(n):
    seeds = set()
    for family in layouts.FAMILIES:
        for i in range(100):
            case, seed = layouts.layout(n, family, i, "reserve")
            assert seed not in seeds
            seeds.add(seed)
            start, end = case["init_xyzs"], case["goal_xyzs"]
            assert start.shape == end.shape == (n, 3)
            assert np.linalg.norm(start[:, :2] - end[:, :2], axis=-1).min() > 0.04 + 0.01 * np.sqrt(
                2
            )
            sites, count = np.unique(end[:, :2], return_counts=True, axis=0)
            assert np.all(count == {"pairs": 2, "towers": 4}.get(family, 1))
            gaps = np.linalg.norm(sites[:, None] - sites[None, :], axis=-1)
            assert (gaps + np.eye(len(sites))).min() >= 0.064
            for level in set(end[:, 2]):
                assert (end[:, 2] == level).sum() == len(sites)


def test_a_pass_through_the_goal_does_not_count_as_stable():
    v = np.tile([0.009, 0.16, 0.12], (25, 1))
    assert dense.settle(v, 25) == dict(clear=True, precise=True, settled=True)
    assert not dense.settle(v, 24)["settled"]
    v[-10, 0] = 0.011
    assert dense.settle(v, 25)["settled"] and not dense.settle(v, 25)["precise"]
    v[-5, 2] = 0.201
    assert not dense.settle(v, 25)["settled"]
    v[-5, 2] = 0.12
    v[-11, 0] = 0.101
    assert dense.settle(v, 25)["settled"]
    v[-1, 0] = 0.041
    assert not dense.settle(v, 25)["settled"]


def test_declaration_uses_only_observed_goal_and_phase():
    x = np.zeros(19 + 9 * 5)
    x[14] = 1.3
    g = np.zeros((5, 3))
    assert dense.ready(x, g, "observe")
    assert not dense.ready(x, g, "release")
    x[19] = 0.225
    assert not dense.ready(x, g, "observe")
