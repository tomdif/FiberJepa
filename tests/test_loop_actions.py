"""Bounded training paths from recorded commands. No simulator required."""

import numpy as np

from experiments.shared.loop_actions import extend, retime


def test_retime_preserves_the_end_if_not_clipped():
    rng = np.random.default_rng(2)
    a = rng.uniform(-0.1, 0.1, (17, 40, 2))
    for n in (10, 15, 50, 75):
        assert np.allclose(retime(a, n).sum(1), a.sum(1))
    assert np.max(retime(a * 100, 10)) == 1


def test_smooth_return_and_exit():
    rng = np.random.default_rng(3)
    source = rng.uniform(-0.1, 0.1, (5, 25, 2))
    frac = np.array([0.0, 0.25, 1.0, -0.2, 1.25])
    u = extend(source, 25, 10, frac, np.linspace(-1.5, 1.5, 5))
    assert u.dtype == np.float32 and u.shape == source.shape
    assert np.allclose(u.sum(1), source.sum(1) * (1 - frac[:, None]), atol=1e-6)
    assert np.array_equal(u[:, :15], retime(source, 15).astype(np.float32))
    assert np.abs(extend(source * 80, 25, 10, frac, 20 * frac)).max() == 1
