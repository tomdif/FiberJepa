"""Distinguish loose neighbors from the objects supporting a tower."""

import numpy as np
import pytest

from experiments.packing import finish, layouts, rebuild
from experiments.packing import precision as u


def test_nearby_cube_can_be_removed():
    x = np.array(
        [
            [0.40, 0.040, 0.020],
            [0.40, 0.040, 0.060],
            [0.40, 0.040, 0.10],
            [0.40, 0.040, 0.14],
            [0.40, -0.001, 0.02],
        ]
    )
    dep = rebuild.dependencies(x)
    assert not dep[4].any() and not dep[:, 4].any()
    np.testing.assert_array_equal(dep[:4, :4], np.triu(np.ones((4, 4), bool), 1))
    g = x.copy()
    g[-1, 1] = -0.24
    which, temp, _, _ = rebuild.priorities(x, g)
    assert not temp and np.flatnonzero(which).tolist() == [4]


def test_displaced_foundation_requires_dismantling():
    g = np.array([[0.40, 0.04, 0.02], [0.40, 0.04, 0.06], [0.40, 0.04, 0.10], [0.40, 0.04, 0.14]])
    x = g.copy()
    x[0, 0] += 0.013
    which, temporary, _, pending = rebuild.priorities(x, g)
    assert temporary
    assert np.flatnonzero(which).tolist() == [3]
    assert np.flatnonzero(pending).tolist() == [0]
    order = [1, 3, 0, 2]
    remapped = rebuild.dependencies(x[order])
    np.testing.assert_array_equal(remapped, rebuild.dependencies(x)[order][:, order])


def test_limits_and_offsets():
    goal = np.zeros((1, 3))
    x = np.zeros(19 + 9)
    x[19] = 0.09
    assert finish.again(x, goal, 100, 0, 6000)
    assert not finish.again(x, goal, 100, 12, 6000)
    assert not finish.again(x, goal, 5900, 1, 6000)
    x[19] = 0.07
    assert not finish.again(x, goal, 100, 0, 6000)


def test_unique_stream_and_recovery():
    old = layouts.SALT.copy()
    with pytest.raises(ArithmeticError):
        with u.stream():
            assert u.SPLIT in layouts.SALT
            raise ArithmeticError
    assert layouts.SALT == old
    assert u.spec()["stream"] == "60d476b6d88d43e6b7ca39af018e01e9f6230b5ce951047621c04f16ba30cf5c"
    assert layouts.SALT == old
