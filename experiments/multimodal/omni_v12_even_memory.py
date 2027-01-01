"""Predict both the order-invariant and order-dependent parts of an effect."""

import numpy as np

from . import omni_v12_order_memory as odd


def even(u):
    # The mean and the mean of squared command magnitudes are unchanged
    # by permutation. Include the intercept so zero controls can have drift.
    a = np.sort(u.astype(np.float64), axis=2)
    return odd.unit(np.concatenate([a.mean(2), (a * a).mean(2), np.ones_like(a[:, :, 0, :1])], axis=-1))


class Effects:
    """One shared fit. No dependence on a query's other candidate sequences."""

    def __init__(self, x, u, y):
        assert u.shape[:2] == y.shape[:2] and u.shape[1] == 4
        self.odd = odd.Memory(x, u, y, np.zeros_like(y), area=True)
        self.state = odd.scene(x)
        self.features = even(u[:, ::2])
        mat = odd.matrix(self.state, self.features, self.state, self.features)
        mat.flat[:: len(mat) + 1] += odd.RIDGE
        means = 0.5 * (y[:, ::2] + y[:, 1::2])
        rhs = means.reshape(len(mat), -1)
        self.alpha = np.linalg.solve(mat, rhs)
        assert np.abs(mat @ self.alpha - rhs).max() < 1.0e-7

    def predict(self, x, u):
        bias = (odd.matrix(odd.scene(x), even(u), self.state, self.features) @ self.alpha).reshape(
            len(x), u.shape[1], -1
        )
        delta, sham = self.odd.predict(x, u, np.zeros_like(bias))
        return bias, delta, sham


def scores(pred, target):
    # The part independent of which action we score is omitted.
    return 2 * target @ pred.swapaxes(-1, -2) - (pred**2).sum(-1)[:, None, :]
