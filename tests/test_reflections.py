"""Event predictions in coordinates unrelated to the observed switch labels."""

from itertools import combinations

import numpy as np
import pytest

from fiberjepa import reflections as r


def test_change_spans_discover_reversible_operators():
    rng = np.random.default_rng(449)
    q = np.linalg.qr(rng.standard_normal((7, 7)))[0]
    masks = np.array([[0, 1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]])
    effects = np.array([q.T @ np.diag(1 - 2 * m) @ q for m in masks])
    before = rng.standard_normal((9, 7))
    ids = np.arange(9) // 3
    after = np.einsum("bi,bij->bj", before, effects[ids])
    matrices, ranks = r.fit(before, after, ids, 3)
    np.testing.assert_array_equal(ranks, [2, 3, 1])
    np.testing.assert_allclose(matrices, effects, atol=1e-12, rtol=0)
    assert max(r.diagnostics(matrices).values()) < 1e-12
    for count in range(4):
        for solution in combinations(range(3), count):
            x = rng.normal(size=7)
            target = x.copy()
            for j in solution:
                target = target @ effects[j]
            assert r.solve(matrices, x, target) == solution


def test_zero_change_does_not_invent_reachability():
    x = np.eye(3)
    ops, ranks = r.fit(x, x, np.zeros(3, dtype=int), 2)
    np.testing.assert_array_equal(ranks, [0, 0])
    assert r.solve(ops, x[0], x[0]) == ()
    assert r.solve(ops, x[0], x[1]) is None
    flip = np.diag([-1, 1, 1])
    assert r.solve(np.stack([flip] * 4), x[0], -x[0]) == (0,)


def test_noncommuting_involutions_and_bad_shapes():
    op = np.stack([np.diag([-1, 1]), np.array([[0, 1], [1, 0]])])
    assert r.diagnostics(op)["commutator"] > 1
    assert r.diagnostics(op)["square"] == 0
    with pytest.raises(ValueError):
        r.fit(np.eye(3), np.eye(3), [0, 1, 2], 2)
    with pytest.raises(ValueError):
        r.solve(op, [1, 0], [np.nan, 0])
    with pytest.raises(ValueError):
        r.solve(np.tile(op, (17, 1, 1)), [0, 1], [1, 0])
