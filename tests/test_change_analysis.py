"""Check the paired unit, decision margins and the direction of a feedback loss."""

import numpy as np
import pytest

from experiments.shared.actuation import CONDITIONS
from experiments.shared.change_lock import LEVEL, TESTS, TOTAL
from experiments.shared.change_methods import METHODS
from experiments.shared.change_report import compare, remaining


def test_balanced_comparisons():
    assert len(TESTS) == len(set(TESTS)) == 16
    assert LEVEL == 1 - 0.05 / 16
    assert len(METHODS) * len(CONDITIONS) * 3 * 1024 == TOTAL
    assert all(a in METHODS and b in METHODS and a != b for _, a, b, _, _ in TESTS)
    assert [m for *_, m in TESTS].count(-2) == 2


def test_equal_policies_and_paired_resampling():
    a = np.full((1024, 3), 25)
    a[1::4] = 0
    b = a.copy()
    r = compare(a, b, 25, -2, np.random.default_rng(0), 1000)
    assert r["above_margin"] and not r["gain"] and r["adjusted"] == [0, 0]
    # All observations in one assignment move in lockstep at the deadline.
    b[3::4] = 26
    s = compare(a, b, 25, 0, np.random.default_rng(0), 1000)
    assert s["gain"] and s["pp"] == 25 and s["adjusted"] == [25, 25]
    assert compare(b, a, 25, 0, np.random.default_rng(0), 1000)["loss"]
    assert compare(b, a, 90, 0, np.random.default_rng(0), 1000)["pp"] == 0
    with pytest.raises(ValueError):
        compare(a[:-1], b[:-1], 90, 0, np.random.default_rng(0), 100)


def test_change_is_after_command_forty():
    a, b = np.array([[40, 41, 0], [0, 70, 71]]), np.array([[0, 40, 47], [0, 75, 0]])
    result = remaining(a, b)
    assert result == dict(still_open=4, first_won=2, second_won=2, first_only=1, second_only=1)
