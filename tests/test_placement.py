"""Check the practice inputs and each way of preferring earlier placement."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.placement_report import rank, score, sources
from experiments.shared.turn_return import GROUPS, accept, move, read_cases
from fiber.placement import TRIALS, Preference, cost


def test_generation_is_feasible_and_balanced():
    q, sig = read_cases("practice")
    assert (
        len(q) == 256 and sig == "7de42e86703399ed8d81f17a4480603837b28a33630e23541340a6e879b9dcfc"
    )
    assert min(r["reached"] for r in q) > 25 and max(r["reached"] for r in q) <= 75
    assert [len(s) for s, _ in sources().values()] == [128, 256]
    for k in GROUPS:
        assert sum(r["kind"] == k for r in q) == 64
        tested = []
        for i in range(20):
            v = move(np.random.default_rng(i), k)
            if v is not None:
                s, u = v
                assert not accept(k, s, s) and u.shape == (75, 2) and u.dtype == np.float32
                assert np.abs(u).max() <= 1.0
                tested.append(u)
        assert tested


def test_weighted_choice_score_includes_misses_and_ties():
    assert score(np.array([0, 75, 76, 90])) == (7, 331)
    assert rank({k: dict(points=5, cost=6) for k in ("c", "a", "b")}) == "a"
    assert rank(dict(first=dict(points=10, cost=200), second=dict(points=9, cost=2))) == "first"
    assert rank(dict(first=dict(points=10, cost=200), second=dict(points=10, cost=2))) == "second"


def test_prefer_same_pose_earlier_or_protect_against_late_change():
    view = SimpleNamespace(
        context=torch.ones(1, 1) * 0.5, turn=torch.ones(1), goal=torch.zeros(1, 6)
    )
    # Two predictions end exactly right but the second arrives late.
    z = torch.zeros(1, 2, 20, 6)
    z[0, 1, :-1, 2] = 0.25
    for name in ["early", "stay", "return"]:
        y = cost(view, z, 1.0, TRIALS[name])
        assert y.shape == (1, 2) and y[0, 0] == 0 and y[0, 1] > 0
    assert (cost(view, z, 1.0, TRIALS["original"]) == 0).all()
    # Reaching the right angles and finger position at different times does not count.
    z[0, 0, :10, 0] = 1.0
    z[0, 0, 10:, 4] = 1.0
    y = cost(view, z, 1.0, TRIALS["touch"])
    assert y[0, 0] > 0 and y[0, 1] == 0
    assert cost(view, z, 1.0, TRIALS["frame"])[0, 0] > cost(view, z, 1.0, TRIALS["original"])[0, 0]
    with pytest.raises(ValueError):
        Preference(lead=-1)
    with pytest.raises(ValueError):
        Preference(window=0)
    with pytest.raises(ValueError):
        Preference(first=1)
