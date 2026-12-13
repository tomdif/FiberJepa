import numpy as np
import pytest

from experiments.tempo.handover import ARMS, PRIMARY, TRACK
from experiments.tempo.handover_report import END, attempts, timing, validate


def example(intervals):
    x = np.zeros((3, END), dtype=bool)
    for i, pairs in enumerate(intervals):
        for left, right in pairs:
            x[i, left:right] = True
    return {
        "override": x,
        **{k: np.zeros((*x.shape, 2)) for k in ("actions", "pose", "pusher", "velocity")},
    }


def test_first_intervention_and_exact_prefix():
    a = example([[(0, 4), (7, 10)], [(3, 10)], []])
    b = example([[(0, 4)], [(3, 10)], []])
    assert attempts(a["override"])[1].tolist() == [8, -1, -1]
    b["actions"][0, 7, 1] = 0.1
    assert timing(a, b).tolist() == [8, -1, -1]
    b["actions"][0, 6, 0] = 0.2
    with pytest.raises(ValueError):
        timing(a, b)


def test_registration_pairs():
    assert PRIMARY == ("once", "mix", 80)
    assert set(ARMS) == {name for row in TRACK for name in row} | {"strict", "sixteen"}
    v = np.array([25, 34, 7, 23, -1, 1, -1, -1]).reshape(1, 1, 1, 8)
    data = {k: v.copy() for k in ARMS}
    validate(data)
    data["mix"][..., 5:7] = [2, 31]
    data["once"][..., -1] = 31
    validate(data)
    data["once"][..., -1] = 30
    with pytest.raises(ValueError):
        validate(data)
    data["once"][..., -1] = 31
    data["strict"][..., -1] = 16
    with pytest.raises(ValueError):
        validate(data)
