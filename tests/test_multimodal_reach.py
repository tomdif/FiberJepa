"""The two new cohorts and the goal intervention have strict episode boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.multimodal import reach, reach_report


def test_reserved_starts():
    assert len(reach_report.starts()) == 4


def test_eligible_deterministic_cohorts():
    lengths = np.full(1000, 100)
    lengths[:100] = 25
    blocked = np.arange(201, 301)
    ep = SimpleNamespace(
        lengths=lengths,
        offsets=100 * np.arange(1000),
        ban=(np.arange(1000) >= 100) & (np.arange(1000) <= 200),
    )
    runs = reach.sample(ep, "cube", blocked)
    again = reach.sample(ep, "cube", blocked)
    for tag, rows in runs.items():
        assert np.array_equal(rows, again[tag])
        assert len(rows) == reach.N
        assert (rows % 100 < 75).all()
    ids = np.concatenate(list(runs.values())) // 100
    assert len(np.unique(ids)) == 2 * reach.N and ids.min() >= 301
    with pytest.raises(ValueError):
        reach.sample(ep, "cube", range(800))


def test_goal_swaps_across_batch_boundaries():
    db = SimpleNamespace(task="cube", act=[], episodes=[], frames=lambda x: np.asarray(x))
    rows = 100 * np.arange(12)
    swap = reach.OtherGoal(db, rows)
    assert np.array_equal(swap.frames(rows), rows)
    goal = rows + 25
    # First goal of the second simulator batch points into the first batch.
    assert np.array_equal(swap.frames(goal[8:]), goal[7:-1])
    assert np.array_equal(swap.frames(goal[:2]), [goal[-1], goal[0]])
    with pytest.raises(ValueError):
        reach.OtherGoal(db, np.array([0, 25]))


def test_paired_success_and_time_cap():
    times = {"a": {}, "b": {}}
    for task in reach.TASKS:
        times["a"][task] = np.array([0, 21, 41, 9])
        times["b"][task] = np.array([2, 22, 0, 0])
    out = reach_report.summary(times, "a", draws=200)
    assert out["totals"]["pooled"]["a"]["25"] == 8
    assert out["totals"]["cube"]["a"]["restricted_mean"] == 30.25
    diff = out["primary_minus_other_pp"]["pooled"]["vs_b_by_50"]
    assert diff["difference"] == 25 and diff["higher"] == 8 and diff["lower"] == 4
