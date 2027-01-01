"""An action-order correction learned jointly from all replayed reversal pairs.

Predict only the part that changes sign under reversal. A shared kernel sees
RGB thumbnails and order signatures. No domain or clip index enters the fit.
"""

import numpy as np

RIDGE = 0.25


def unit(x, eps=1.0e-5):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def signature(u, area=True):
    # Stable real arithmetic for zero-sum and palindromic sequences.
    assert u.ndim == 4 and u.shape[-2:] == (16, 8)
    u = u.astype(np.float64)
    t = np.arange(16) - 7.5
    moment = np.einsum("ntad,a->ntd", u, t)
    if not area:
        return unit(moment)
    accum = u.cumsum(-2) - u
    twice = np.swapaxes(accum, -2, -1) @ u
    skew = twice - twice.swapaxes(-2, -1)
    i, j = np.triu_indices(8, 1)
    return np.concatenate((unit(moment), unit(skew[..., i, j])), axis=-1) / np.sqrt(2.0)


def scene(x):
    assert x.shape[1:] == (8, 8, 3) and x.dtype == np.uint8
    return x.reshape(len(x), -1).astype(np.float64) / (255 * np.sqrt(8 * 8 * 3))


def gram(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-np.maximum(d, 0) / 0.05)


def pair_delta(v):
    return (v[:, ::2] - v[:, 1::2]) * 0.5


def matrix(a, u, b, w):
    # K((x,u),(x',u')) = K_image(x,x') <signature(u),signature(u')>.
    g = gram(a, b)
    p = u.reshape(-1, u.shape[-1]) @ w.reshape(-1, w.shape[-1]).T
    p.reshape(len(a), u.shape[1], len(b), w.shape[1])[:] *= g[:, None, :, None]
    return p


class Memory:
    def __init__(self, x, actions, target, prior, area=True):
        assert x.shape[0] == len(actions) and actions.shape[1] == 4
        assert target.shape == prior.shape and target.shape[:2] == actions.shape[:2]
        assert np.array_equal(actions[:, 0::2], actions[:, 1::2, ::-1])
        self.area = area
        self.state = scene(x)
        self.u = signature(actions[:, ::2], area)
        k = matrix(self.state, self.u, self.state, self.u)
        k.flat[:: len(k) + 1] += RIDGE
        y = pair_delta(target.astype(np.float64))
        p = pair_delta(prior.astype(np.float64))
        # Positive and broken-correspondence comparison share the exact same solver.
        rhs = np.concatenate([y - p, y[:, ::-1] - p], axis=-1).reshape(len(k), -1)
        self.alpha = np.linalg.solve(k, rhs)
        assert np.abs(k @ self.alpha - rhs).max() < 1e-7

    def predict(self, x, actions, prior):
        assert actions.shape[:2] == prior.shape[:2] and len(actions) == len(x)
        q = signature(actions, self.area)
        k = matrix(scene(x), q, self.state, self.u)
        y = (k @ self.alpha).reshape(len(x), actions.shape[1], -1)
        true, swap = np.split(y, 2, -1)
        return prior + true, prior + swap
