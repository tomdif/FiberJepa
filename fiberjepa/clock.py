"""Duration and shape from when the embedding traverses fractions of its path.

The same fitted linear map can read camera or wrist movement. It is a readout
of a completed observation. It does not predict future actions or identify
which object moved. Frame period, start of motion, and an observed stop matter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

QUANTILES = 32
TIMES = (20, 16, 12)


def changes(sequence):
    """Euclidean distance across one and two observation intervals."""
    x = np.asarray(sequence, dtype=np.float64)
    if x.ndim < 2 or x.shape[-2] < 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected three or more nonempty finite observations")
    return (
        np.linalg.norm(np.diff(x, axis=-2), axis=-1),
        np.linalg.norm(x[..., 2:, :] - x[..., :-2, :], axis=-1),
    )


def exponent(one, two):
    """Estimate a local power law from adjacent short and long chords.

    Straight uniform motion with chord length proportional to elapsed time
    raised to alpha yields 2**alpha when interval length doubles. Curvature,
    motion reversal, noise and occlusion can also change this ratio.
    """
    x = np.asarray(one, dtype=np.float64)
    y = np.asarray(two, dtype=np.float64)
    if (
        x.ndim < 1
        or x.shape[-1] < 2
        or not x.size
        or y.shape != x[..., :-1].shape
        or not all(np.isfinite(z).all() and (z >= 0).all() for z in (x, y))
    ):
        raise ValueError("Expected matching finite nonnegative distances")
    a, b = x[..., :-1], x[..., 1:]
    scale = np.minimum(a, b)
    total = scale.sum(-1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("Two consecutive changes are required")
    ratio = np.divide(2 * y, a + b, out=np.ones_like(y), where=(a + b) > 0)
    log = np.log2(np.clip(ratio, 1, 2))
    return ((scale / total) * log).sum(-1).clip(1 / 3, 1)


def fractions(one, two=None):
    """One row per sequence, with unit mass spread across time intervals."""
    d = np.asarray(one, dtype=np.float64)
    if d.ndim < 1 or d.shape[-1] < 2 or not d.size or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Expected finite nonnegative distances")
    peak = d.max(-1, keepdims=True)
    if np.any(peak == 0):
        raise ValueError("No movement")
    w = d / peak
    if two is not None:
        w = w ** (1 / exponent(d, two)[..., None])
    return w / w.sum(-1, keepdims=True)


def times(weights):
    """Return 32 inverse CDF samples, with uniform movement inside each interval."""
    w = fractions(weights)
    cdf = w.cumsum(-1)
    levels = (np.arange(QUANTILES) + 0.5) / QUANTILES
    left = np.concatenate([np.zeros_like(cdf[..., :1]), cdf[..., :-1]], axis=-1)
    # Generalized inverse, taking the earliest time when a level is reached.
    j = (cdf[..., None, :] < levels[:, None]).sum(-1)
    a = np.take_along_axis(left, j, axis=-1)
    b = np.take_along_axis(w, j, axis=-1)
    return j + (levels - a) / b


class Estimate(NamedTuple):
    duration: np.ndarray
    shape: np.ndarray
    code: np.ndarray


@dataclass(frozen=True)
class QuantileClock:
    """Two real-valued predictions with a total of 66 fitted coefficients."""

    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        for name, shape in (("weight", (QUANTILES, 2)), ("bias", (2,))):
            a = np.asarray(getattr(self, name), dtype=np.float64).copy()
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid clock parameters")
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    @classmethod
    def fit(cls, weights, *, ridge=0.01):
        """Rows contain plain slow, plain normal, smooth normal and plain fast."""
        z = times(weights)
        if z.ndim != 3 or z.shape[1] != 4 or len(z) < 2 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Expected four calibration records for each of at least two starts")
        means = z.mean(0)
        slow, normal, smooth, fast = means
        directions = np.stack([(slow - fast) / (TIMES[0] - TIMES[2]), smooth - normal], -1)
        residue = (z - means).reshape(-1, QUANTILES)
        cov = residue.T @ residue / len(residue)
        regularizer = ridge * max(1e-12, float(np.trace(cov) / QUANTILES))
        dual = np.linalg.solve(cov + regularizer * np.eye(QUANTILES), directions)
        gram = directions.T @ dual
        if np.linalg.cond(gram) > 1e10:
            raise ValueError("Independent timing directions are required")
        weight = dual @ np.linalg.inv(gram)
        bias = np.array([TIMES[1], 0]) - normal @ weight
        return cls(weight, bias)

    def read(self, weights, *, relative=True):
        """Coordinates are duration in sample intervals and relative smoothing.

        Codes 0–5 select a nominal pace and style. Code 6 flags a nonpositive
        extrapolation. This classification is separate from estimating duration.
        """
        z = times(weights) @ self.weight + self.bias
        n, delta = z[..., 0], z[..., 1]
        valid = n > 0
        y = np.divide(TIMES[1] * delta, n, out=np.zeros_like(n), where=valid) if relative else delta
        pace = np.abs(n[..., None] - TIMES).argmin(-1)
        code = np.where(valid, 2 * pace + (y > 0.5), 6)
        return Estimate(n, y, code)

    def __call__(self, sequence):
        return self.read(fractions(*changes(sequence)))
