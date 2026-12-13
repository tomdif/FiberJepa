import numpy as np
import pytest

from experiments.shared.candidate_report import WIDTH, describe, fields


def test_ties_and_rank_are_one_based():
    cost = np.zeros(WIDTH)
    cost[2:5] = -1.0
    hit = np.zeros(WIDTH, dtype=np.uint8)
    hit[[4, 65, 256, 640]] = 25
    row = fields(42, 5, "turn", cost, hit, 18)
    assert row == (42, 5, "turn", 3, 0, 3, 5, 1, 1, 1, 0, 0, 1, 18)
    stats = describe(np.array([row[3:]]))
    assert stats["by_rank"]["2"] == 0 and stats["by_rank"]["4"] == 1
    assert stats["missed_choice"] == 1 and stats["no_path"] == 0
    assert stats["both"] == stats["feedback_only"] == 1


def test_none_means_no_open_loop_option():
    cost = np.arange(WIDTH)
    hit = np.zeros(WIDTH, dtype=int)
    none = fields(0, 7, "turn", cost, hit, 18)
    hit[0] = 25
    first = fields(0, 8, "turn", cost, hit, 0)
    stats = describe(np.array([none[3:], first[3:]]))
    assert stats["selected"] == stats["no_path"] == stats["new_path"] == 1
    assert stats["committed_only"] == 1 and stats["missed_choice"] == 0
    hit[0] = 26
    with pytest.raises(ValueError):
        fields(0, 8, "turn", cost, hit, 0)
