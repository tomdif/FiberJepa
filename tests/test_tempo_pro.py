"""Offline checks for the separate original-T transfer study."""

import numpy as np

from experiments.tempo_pro.analyze import REGISTERED, grade, one
from experiments.tempo_pro.design import LOCK, configuration
from experiments.transfer.records import read, sha


def test_public_t_registration():
    assert sha(LOCK) == REGISTERED
    meta = read(LOCK)
    meta.pop("utc")
    assert configuration() == meta


def test_public_t_checks_the_post_command_streak():
    e = np.zeros((25, 5, 2), dtype=np.float32)
    e[:, 0, 0] = 20.0
    e[:15, 1, 0] = 21.0
    e[:16, 2, 1] = 1.0
    e[[6, 16], 3, 1] = 1.0
    e[:, 4, 1] = np.float32(np.deg2rad(20.0))
    first = grade(e)
    np.testing.assert_array_equal(first, [10, 25, -1, -1, 10])
    total = one(first)
    assert total["median_lower"] == 10
    assert total["by_cap"]["20"] == 2 and total["by_cap"]["25"] == 3


def test_public_t_median_follows_torch_lower_convention():
    result = one(np.array([22, 14, 37, 11, -1]))
    assert result["median_lower"] == 14 and result["solved"] == 4
    assert one(np.full(11, -1))["median_lower"] is None
