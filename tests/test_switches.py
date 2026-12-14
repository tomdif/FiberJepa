"""Action coordinates recover exact plans under a hidden orthogonal mixing."""

import math

import numpy as np
import pytest

from experiments.packing import distance
from fiberjepa import switches


def rotation(k):
    return np.linalg.qr(np.random.default_rng(777).normal(size=(k, k)))[0]


def test_mixed_coordinates_and_arbitrary_endpoints():
    a = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1]])
    inv = switches.binary_inverse(a)
    np.testing.assert_array_equal((inv @ a) % 2, np.eye(3))
    mix = rotation(3)
    ops = mix.T @ (np.eye(3) * (1 - 2 * a[:, None, :])) @ mix
    x = np.array([0.25, -2.25, 3.75])
    mask = np.arange(8)[:, None] >> np.arange(3) & 1
    start = x * (1 - 2 * mask)
    data = start @ mix
    plans = mask @ inv % 2
    for order in (np.arange(3), np.array([2, 0, 1])):
        s = switches.discover(ops[order])
        got = s.presses(data, x @ mix)
        np.testing.assert_array_equal(got, plans[:, order])
        np.testing.assert_array_equal(s.coordinates(data) ^ s.coordinates(x @ mix), got)
        every = s.distance(data[:, None, :], data[None, :, :])
        np.testing.assert_array_equal(every, (plans[:, None] != plans).sum(-1))
    with pytest.raises(ValueError, match="different orbits"):
        s.presses(data, x @ mix * 2)
    with pytest.raises(ValueError, match="Zero projection"):
        s.coordinates([0, 0, 1] @ mix)
    with pytest.raises(ValueError, match="finite"):
        s.coordinates([0, 0, math.nan])


def test_reject_ambiguous_switches():
    with pytest.raises(ValueError, match="commute"):
        switches.discover([np.diag([1, -1]), np.fliplr(np.eye(2))])
    with pytest.raises(ValueError, match="symmetric"):
        switches.discover([np.diag([1, -1]), np.zeros((2, 2))])
    with pytest.raises(ValueError, match="Indistinguishable"):
        switches.discover([np.eye(2)] * 2)
    for invalid in ([[1, 0], [1, 0]], [[2]], [1, 0], [], [[1, 0, 1], [0, 0, 1]]):
        with pytest.raises(ValueError):
            switches.binary_inverse(invalid)


def test_real_wiring_and_tied_ranks():
    a = distance.oracle()
    np.testing.assert_array_equal(a.sum(1).reshape(4, 6)[0], [3, 4, 4, 4, 4, 3])
    np.testing.assert_array_equal(switches.parity(a, switches.binary_inverse(a)), np.eye(24))
    # A single wrong corner light needs a long sequence.
    assert switches.binary_inverse(a)[0].sum() > 1
    counts = np.diag([1, 4, 6, 4, 1])
    assert distance.spearman(counts) == 1.0
    assert distance.spearman(counts[:, ::-1]) == -1.0
    assert distance.spearman(np.ones((3, 3))) == 0.0
