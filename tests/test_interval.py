"""Check ten-command timing, the missing midpoint and the evidence contract."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.choose_interval import choose, metadata, rank
from experiments.shared.interval_lock import ARMS, REGRESSION, TOTAL, grid, names
from experiments.shared.interval_report import comparisons, criterion
from experiments.shared.transfer import PUSH
from experiments.shared.windows import SIZES
from fiber.interval import TRIALS, Interval, Ten, route_midpoint


class Mock:
    def __init__(self, length):
        self.calls = 0
        self.net = self
        self.length = length

    def recurrent(self, obs, memory):
        self.calls += 1
        stream = np.arange(self.length, dtype=np.float32) / 25
        plan = np.broadcast_to(stream[None, :, None], (len(memory), self.length, 2)).copy()
        states = [
            (
                (m[0] if m else 0) + 5,
                torch.tensor([float(self.calls)]),
                torch.arange(5, self.length),
                None,
            )
            for m in memory
        ]
        return plan, states

    def observe(self, x, old, h, mark):
        self.observed = (x, old, h, mark)
        return old

    def predict(self, x, m, block):
        self.moved = block
        return x + 1

    field = None


@pytest.mark.parametrize("predict", [False, True])
@pytest.mark.parametrize("length", [5, 10, 25])
def test_one_plan_without_midpoint_access(length, predict):
    who = Ten.__new__(Ten)
    who.actor = Mock(length)
    who.spec = Interval((length // 5,), predict)
    obs = SimpleNamespace(replan=False, history=np.zeros((2, 5, 2), np.float32))
    a, u = who.recurrent(obs, [None, None])
    assert who.actor.calls == 1 and a.shape == (2, 10, 2)
    np.testing.assert_array_equal(a[0, :5, 0], np.arange(5, dtype=np.float32) / 25)
    assert (a[:, 5:] == 0).all() if length == 5 else (a[:, 5:] > 0).all()
    assert u[0][0] == 10 and u[0][1].item() == 1 + predict
    assert list(u[0][2]) == list(range(10, length))
    assert hasattr(who.actor, "observed") == predict
    if predict:
        np.testing.assert_array_equal(who.actor.moved[:, :, :2], a[:, :5])
        assert not who.actor.moved[:, :, 2:].any()
        assert not who.actor.observed[-1].any()
    obs.replan = True
    obs.history = a[:, 5:].copy()
    _, v = who.recurrent(obs, u)
    assert who.actor.calls == 2 and v[0][0] == 20
    if predict:
        _, old, h, mark = who.actor.observed
        assert (old == 2).all() and mark.all()
        np.testing.assert_array_equal(h[:, :, :2], a[:, 5:])
    with pytest.raises(ValueError):
        who.recurrent(obs, [(15, *s[1:]) for s in u])


def test_route_remembers_estimated_midpoint_without_corrupting_the_start():
    kernel = np.zeros((3, 5, 2))
    kernel[1, :2] = np.eye(2) / 55.5
    field = SimpleNamespace(kernel=kernel)
    carry = (1, np.array([2.0, 5.0]), 1.5)
    moves = np.zeros((5, 5))
    moves[:, 0] = 1
    moves[:, 1] = -0.2
    k, q, factor = route_midpoint(field, carry, moves)
    assert k == 1 and factor == 1.5 and route_midpoint(field, None, moves) is None
    np.testing.assert_allclose(q, [9.5, 3.5])
    np.testing.assert_array_equal(carry[1], [2, 5])


def test_clock_choice_equalizes_domains_and_excludes_controls():
    scores = {k: dict(points=10, cost=50) for k in TRIALS}
    scores.update(regular=dict(points=60, cost=1), held_frame=dict(points=50, cost=2))
    assert choose(scores) == min(TRIALS)
    scores["rolling_raw"]["cost"] = 49
    assert choose(scores) == "rolling_raw"
    scores["finish"]["points"] = 11
    assert choose(scores) == "finish"
    a = rank(np.array([90, 35]), np.array([0]))
    b = rank(np.array([0, 0]), np.array([210]))
    assert a["points"] == b["points"] and a["cost"] < b["cost"]
    with pytest.raises(ValueError):
        Interval((0,))
    for k, v in TRIALS.items():
        base = {"short": {"rule": {}, "extension": {}}}
        d = metadata(base, k)
        assert d["rule"]["horizons"][::2] == list(v.stages)
        assert d["rule"]["horizons"] == d["extension"]["schedule"]
        assert "horizons" not in base["short"]["rule"]


def test_sparse_trial_topology_and_constant_outcomes():
    assert sum(SIZES[p] for p, _, _ in grid()) == TOTAL
    assert len(grid(True)) * 50 == REGRESSION
    assert len(names("cube")) == 2
    assert criterion(np.zeros((5, 3)), 0, -1, [1, 1, 2, 3, 4]) == (False, None)
    outcomes = {p: {k: np.ones((n, 3), int) for k in ARMS} for p, n in SIZES.items()}
    groups = {p: np.arange(n) for p, n in SIZES.items()}
    groups[PUSH] %= 108
    outcomes[PUSH]["held_frame"][:] = 0
    tests = comparisons(outcomes, groups, reps=100)
    assert [x["passed"] for x in tests] == [True, False, True, False]
    assert tests[0]["adjusted_pp"] == [100, 100]
    assert tests[2]["equal_cluster_upper_pp"] < 1
    assert tests[-1]["pp"] == 0
