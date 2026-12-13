"""Test the paired analysis and numeric checks without inspecting a policy run."""

import numpy as np
import pytest

from experiments.shared.transcript import sha
from experiments.shared.turn_lock import CROSS, TESTS, lock
from experiments.shared.turn_methods import E5, METHODS, e5_clock
from experiments.shared.turn_report import bootstrap
from experiments.shared.turn_test import commands


def test_two_stage_counts():
    data, _ = lock()
    assert len(METHODS) == 15 and len(data["trials"]) == 45
    assert data["total"] == 45 * 1024 and data["external"] == 256 * 6
    assert len(set(data["subset"])) == 256
    assert np.bincount(np.asarray(data["subset"]) // 256).tolist() == [64] * 4
    assert len(TESTS) + len(CROSS) == 12
    for method in E5:
        step, stages = e5_clock(method)
        assert step * len(stages) >= 90 and min(stages) * 5 >= step


def test_difference_keeps_repeats_together():
    a = np.zeros((8, 3), int)
    # Each stratum has two identical cases and must contribute a quarter.
    a[:2] = 17
    a[2:4, :2] = 84
    a[4:6, :1] = 90
    b = np.zeros_like(a)
    result = bootstrap(a, b, np.random.default_rng(165), 1000)
    assert result["pp"] == 50 and result["adjusted"] == [50, 50] and result["supported"]
    assert bootstrap(b, a, np.random.default_rng(165), 1000)["reverse"]
    assert not bootstrap(a, a, np.random.default_rng(65), 500)["supported"]


def test_actions_check_signed_zero_and_bound():
    u = np.zeros((90, 2), dtype="<f4")
    u[0, 1] = 1.1
    r = dict(
        episode=1,
        start=0,
        row=76,
        first_hit=2,
        success=True,
        actions=u[:2].tolist(),
        actions_sha256=sha(u.tobytes()),
    )
    with pytest.raises(ValueError, match="Bounds"):
        commands(r, 1, "wide")
    assert commands(r, 1, "e5").shape == (2, 2)
    r["actions"][0][0] = -0.0
    with pytest.raises(ValueError, match="Digest"):
        commands(r, 1, "e5")
