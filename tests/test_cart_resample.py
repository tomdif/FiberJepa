"""Credit each intervention exactly once. A tie on either side counts for half."""

import numpy as np
import pytest

from experiments.multimodal import resample as r


def test_predictions_ties_and_pair_rmse_in_native_units():
    truth = np.array([-1, 2, 0, 1, 1, 1], float)
    cart = np.stack((truth, truth.reshape(-1, 2)[:, ::-1].reshape(-1), np.zeros_like(truth)))
    score, sq = r.measures(cart, truth)
    np.testing.assert_array_equal(score, [[100, 100, 50], [0, 0, 50], [50, 50, 50]])
    np.testing.assert_array_equal(sq[0], 0)
    np.testing.assert_array_equal(sq[1], [9e6, 1e6, 0])
    np.testing.assert_array_equal(sq[2], [2.5e6, 0.5e6, 1e6])
    with pytest.raises(ValueError):
        r.measures(cart[:, :-1], truth[:-1])
    cart[2, -1] = np.nan
    with pytest.raises(ValueError):
        r.measures(cart, truth)
