"""Motion-only witnesses never see a goal, an object, or the next state."""

import numpy as np
import pytest
import torch

from experiments.packing import motor_transfer as t


@pytest.mark.parametrize("length", [8, 9, 15, 16, 18, 24, 40, 43])
def test_two_previous_actions_and_complete_targets(length):
    rng = np.random.default_rng(17)
    u = rng.normal(size=(length, 5)).astype(np.float32)
    x = rng.normal(size=((length + 7) // 8, 19 + 9 * 16))
    end = rng.normal(size=x.shape[1])
    x[:, 19:] = np.nan
    end[19:] = np.nan
    old, prev, actions, y = t.bursts(x, u, end)
    n = length // 8
    assert old.shape == y.shape == (n, 19)
    assert prev.shape == (n, 2, 5)
    np.testing.assert_array_equal(prev[0], np.zeros((2, 5)))
    for i in range(n):
        np.testing.assert_array_equal(old[i], x[i, :19])
        np.testing.assert_array_equal(actions[i], u[i * 8 : (i + 1) * 8])
        if i:
            np.testing.assert_array_equal(prev[i], u[i * 8 - 2 : i * 8])
        target = end if (i + 1) * 8 == length else x[i + 1]
        np.testing.assert_array_equal(y[i], target[:19])
    with pytest.raises(ValueError):
        t.bursts(x[:-1], u, end)


def test_scale_wrapping_and_unobserved_channels():
    x = torch.zeros(1, 12, dtype=torch.float64)
    y = x.clone()
    y[0, :5] = torch.tensor([0.003, 0.004, 0, np.deg2rad(359), 0.25], dtype=torch.float64)
    y[0, 5:] = 100
    np.testing.assert_allclose(t.score(x, y), [[5, 1, 0.75]], atol=1e-10, rtol=0)
    raw = np.zeros((1, 19))
    raw[0, 18] = 0.379
    state, mask, contact = t.kinetic.fields(raw)
    assert state.shape == (1, 12) and mask.sum() == 11 and not mask[0, 5]
    assert contact.item() == pytest.approx(0.379)
