"""Regression tests for blocked forecasting comparisons across stations."""

import numpy as np
import pytest

from experiments.multimodal.outside_report import samples, timing


def test_station_scores_use_common_weeks_and_equal_weights():
    draws = np.array([[1, 1], [2, 0], [0, 2]])
    a = (np.array([400, 100]), np.array([400, 900])[:, None, None])
    b = (np.array([1, 1]), np.array([25, 4])[:, None, None])
    out = samples([a, b], draws)
    np.testing.assert_allclose(out[:, 0, 0], [(np.sqrt(1300 / 500) + np.sqrt(29 / 2)) / 2, 3, 2.5])


def test_missing_station_is_not_silently_dropped():
    with pytest.raises(ValueError, match="No scored"):
        samples([(np.array([4, 0]), np.array([6, 0])[:, None, None])], np.array([[0, 2]]))


def test_detect_future_pairs_or_different_context_per_query():
    d = dict(
        origin=np.array([167, 168, 218], "<i4"),
        block=np.array([160, 160, 160], "<i4"),
        latest=np.array([159] * 3, "<i4"),
        pairs=np.array([60] * 3, "<i2"),
    )
    timing(d, 160, 230)
    d["latest"][2] = 161
    with pytest.raises(ValueError, match="Unavailable"):
        timing(d, 160, 230)
    d["latest"][2] = 160
    with pytest.raises(ValueError, match="changed"):
        timing(d, 160, 230)
    with pytest.raises(ValueError, match="out-of-range"):
        timing(d, 160, 226)
