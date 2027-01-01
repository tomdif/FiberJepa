"""Unit tests for clocks, including exact dilation and disjoint reach designs."""

import numpy as np
import pytest

from experiments.multimodal import clock_reaches as trial
from fiberjepa import clock


def template(n, smooth):
    grid = np.ones(n)
    if smooth:
        grid = np.repeat([1.0, 3.0, 3.0, 1.0], n // 4)
    return np.pad(grid, (0, 28 - n))


def test_inverse_cdf_and_zeros():
    q = (np.arange(32) + 0.5) / 32
    np.testing.assert_allclose(clock.times([0, 1, 1, 0]), 1 + 2 * q)
    np.testing.assert_allclose(clock.times([0, 1, 0]), 1 + q)
    # At an exact plateau take the earliest point in the level set.
    assert clock.times([1, 0, 63])[0] == 1
    for w in ([0, 0, 0], [2, -0.1, 3], [np.nan, 0], []):
        with pytest.raises(ValueError):
            clock.times(w)


def test_change_exponent_and_invariances():
    w = np.arange(8, dtype=float)
    line = np.column_stack((w, 3 * w))
    arc = clock.changes(line)
    np.testing.assert_allclose(clock.exponent(*arc), 1)
    np.testing.assert_allclose(clock.exponent(*(v**0.5 for v in arc)), 0.5)
    u = np.array([1.0, 9.0, 4.0])
    alpha = np.full(3, 0.5)
    np.testing.assert_allclose(
        clock.fractions(u**alpha, (u[1:] ** 0.5 + u[:-1] ** 0.5) / 2 * np.sqrt(2)), u / u.sum()
    )
    q = np.array([[0.6, -0.8], [0.8, 0.6]])
    np.testing.assert_allclose(
        clock.fractions(*clock.changes((line @ q + 41) * 1e-8)), clock.fractions(*arc)
    )
    with pytest.raises(ValueError):
        clock.exponent([1, 0, 1], [1, 1])
    with pytest.raises(ValueError):
        clock.exponent([1, 2, 3], [1])


def test_learned_shape_survives_time_dilation():
    study = np.stack(
        [template(n, k) for n, k in ((20, False), (16, False), (16, True), (12, False))]
    )
    fit = clock.QuantileClock.fit(np.stack([study, study * 2]))
    assert fit.weight.size + fit.bias.size == 66
    n = np.repeat([24, 20, 16, 12, 8], 2)
    label = np.tile([0, 1], 5)
    inputs = np.stack([template(k, m) for k, m in zip(n, label, strict=True)])
    y = fit.read(inputs)
    np.testing.assert_allclose(y.duration, n, atol=1e-10)
    np.testing.assert_allclose(y.shape, label, atol=1e-10)
    np.testing.assert_array_equal(y.code, [0, 1, 0, 1, 2, 3, 4, 5, 4, 5])
    assert not np.allclose(fit.read(inputs, relative=False).shape, label)
    with pytest.raises(ValueError):
        clock.QuantileClock.fit(np.ones((3, 4, 28)))


def test_fresh_timing_and_paired_positions():
    assert len(set(trial.seeds())) == 128
    covered = set()
    for j, s in enumerate(trial.seeds()):
        n = trial.duration_targets(j, "both")
        covered.update(n)
        assert not set(n).intersection(clock.TIMES)
        np.testing.assert_array_equal(n, trial.duration_targets(j, "arc"))
        np.testing.assert_array_equal(n, trial.duration_targets(j, "pace"))
        np.testing.assert_array_equal(n[::2], n[1::2])
        _, _, side = trial.setup(s)
        start, goal = trial.old.route(s)
        reach = trial.points(start, goal, n[0], False, side)
        other = trial.points(start, goal, n[0], True, 0)
        assert reach.shape == other.shape == (28, 3)
        for x in (reach, other):
            np.testing.assert_allclose(
                x[n[0] - 1 :], np.broadcast_to(goal, x[n[0] - 1 :].shape), atol=1e-12
            )
    assert covered == set(sum(trial.DURATIONS, ()))
