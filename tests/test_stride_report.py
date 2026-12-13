"""Synthetic first hits test grouping, margins and the exact loss bound."""

import numpy as np
import pytest

from experiments.stride.report import describe, hit, previous, registered, upper_loss, verify


def test_registration_matches_source_and_public_reference():
    lock, panels = verify()
    assert len(previous(panels["public"])) == 50
    assert len(panels["reserve"]) == 100
    assert lock["draws"] == 50000


def test_exact_final_harm_requires_zero_on_100():
    assert upper_loss(0, 100) == pytest.approx(1.0 - 0.01 ** (1 / 100))
    assert upper_loss(0, 100) < 0.05 < upper_loss(1, 100)
    assert upper_loss(100, 100) == 1


def test_three_fits_are_one_episode_and_original_loss_can_veto():
    lock, _ = verify()
    fresh = {k: np.full((100, 3), 20) for k in (*lock["methods"], *lock["references"])}
    fresh["clasp5"][:] = 10
    fresh["inverse"][:, 0:2] = 10
    result = registered(fresh, lock)
    assert result["faster_with_preservation"] and result["beats_inverse_by_10"]
    assert result["tests"][3]["interval99_pp"] == pytest.approx([100 / 3, 100 / 3])
    assert result["tests"][4]["equal"] == 100
    fresh["clasp5"][13] = [0, 0, 0]
    result = registered(fresh, lock)
    assert result["episodes_losing_any_fit"] == 1
    assert not result["faster_with_preservation"]


def test_failure_does_not_count_as_fast():
    lock, _ = verify()
    x = np.array([[0, 10, 30], [11, 1, 15]])
    assert hit(x, 10).sum() == 2
    r = describe({"fixed": x}, lock)["fixed"]
    assert r["by"]["30"] == 5 and r["by"]["15"] == 4
    assert r["capped"] == pytest.approx(97 / 6)
