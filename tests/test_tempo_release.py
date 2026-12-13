"""Event reconstruction, paired counts and corruption checks on corner follow-ups."""

import numpy as np
import pytest

from experiments.replication.design import COUNT
from experiments.tempo import gap_report as gap
from experiments.tempo import rescue_report as full


def test_early_release_and_final_position():
    values = np.array([[-1, 8, 1, 12, 15, 16, 0], [29, 25, -1, 20, 30, 31, 1]])
    gap.check(values)
    for slot, bad in ((0, 3), (1, 0), (2, 61), (3, -2), (4, 0), (5, 1), (6, 1)):
        invalid = values.copy()
        invalid[0, slot] = bad
        with pytest.raises(ValueError):
            gap.check(invalid)


def test_counts_allow_canceling_reversals():
    new = np.array([[True, False], [True, True], [False, False]])
    alt = np.array([[False, True], [False, False], [False, True]])
    assert gap.paired(new, alt) == dict(n=3, wins=3, losses=2, pairs_up=1, pairs_down=1)


def test_every_pair_and_start_must_match():
    header = ("name", "pair", "start", "hold")
    s = "name,pair,start,hold\n" + "".join(f"cat,4,{i},14\n" for i in range(COUNT))
    parsed = gap.table_rows(s, header, [4], ["cat"])
    assert np.all(parsed["cat"] == 14)
    for other in (s.replace(",4,", ",5,"), s.replace(",1,14", ",0,14"), s[:15], s + s):
        with pytest.raises(ValueError):
            gap.table_rows(other, header, [4], ["cat"])


def test_lost_hold_cannot_precede_action_difference():
    r = np.array([[9, 18, 6, 8, -1]])
    z = np.array([[9, -1, 6, 8, 18]])
    full.check(z, r)
    for slot, value in ((0, 10), (1, 17), (2, 8), (3, 81), (4, 19), (4, -1)):
        other = z.copy()
        other[0, slot] = value
        with pytest.raises(ValueError):
            full.check(other, r)
