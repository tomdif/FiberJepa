"""No crossing a reset, no wrong block, no truncation of a complete last burst."""

import numpy as np
import pytest

from experiments.packing import chunk, impulse
from experiments.packing import forecast as f


def examples(n):
    x = np.random.default_rng(1).standard_normal((n, 37))
    return x


def test_local_prediction_uses_selected_block_and_same_index_at_end():
    obs = examples(4)
    blocks = np.array([1, 0, 0, 1])
    actual = f.local(obs, blocks)
    for i in range(4):
        np.testing.assert_array_equal(actual[i].astype(np.float32), chunk.body(obs[i], blocks[i]))
    with pytest.raises(ValueError):
        f.local(obs, blocks + 1)


@pytest.mark.parametrize("length", [8, 9, 15, 16, 17, 24, 28])
def test_boundaries(length):
    rng = np.random.default_rng(661)
    u = rng.standard_normal((length, 5)).astype(np.float32)
    blocks = rng.integers(2, size=length)
    n = length // 8
    x = examples((length + 7) // 8)
    end = examples(10)[-1]
    z, recorded, y, lag = f.boundaries(x, u, blocks, end)
    assert len(z) == len(y) == n
    np.testing.assert_array_equal(recorded.reshape(-1, 5), u[: n * 8])
    expect = x[n] if length % 8 else end
    np.testing.assert_array_equal(y[-1].astype(np.float32), chunk.body(expect, blocks[(n - 1) * 8]))
    h = np.zeros((3, 5))
    coef = impulse.load()
    for j in range(n):
        increments = []
        for action in recorded[j]:
            increments.append(np.r_[action, h.ravel(), 1.0] @ coef)
            h = np.vstack([action, h[:-1]])
        np.testing.assert_allclose(lag[j] @ coef, np.sum(increments, axis=0), rtol=0, atol=1e-11)


def test_native_units_and_shortest_angle():
    x = np.zeros((1, 24))
    x[0, 15] = -1
    y = f.accumulate(x, np.array([[0.03, 0.04, 0, np.deg2rad(359)]]))
    y[0, 17] = -0.1
    y[0, 21] = 0.3
    np.testing.assert_allclose(f.error(x, y), [[5, 1, 0.1, 30]], rtol=0, atol=1e-10)
