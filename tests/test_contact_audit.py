import numpy as np
import pytest

from experiments.shared.contact_audit import events, goal_met
from experiments.shared.contact_report import FIELDS, ID, measure


def test_joint_move_requires_both_positions_and_orientation():
    zero = np.zeros(7)
    where = np.array([6, 8, 0, 12, 2 * np.pi - 0.1, 0.0, 0.0])
    e = events(where, zero, True)
    np.testing.assert_allclose(e, [10.0, 12.0, np.rad2deg(0.1), 1])
    assert goal_met(e)
    assert not goal_met([12.0, 16.0, 19.0, 0])
    assert not goal_met([0.0, 0.0, 20.0, 1])
    assert not goal_met([15.0, 15.0, 2.0, 0])


def test_best_step_is_one_instant_and_earliest_tie():
    data = {
        "first": 0,
        "initial": [0, 0, 0, 0],
        "steps": [[0, 21, 9, 1], [21, 0, 7, 0], [9, 13, 31, 1]],
    }
    m = dict(zip(FIELDS[len(ID) :], measure(data, 3), strict=True))
    assert m["finger_close"] and m["block_close"] and m["angle_close"]
    assert m["object_close"] and m["joint_position"] and m["contact_steps"] == 2
    assert m["best_step"] == 1 and m["position"] == 21 and m["angle"] == 9
    with pytest.raises(ValueError, match="Success mismatch"):
        measure(dict(data, first=3), 3)
