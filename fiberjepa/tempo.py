"""Read timing from changes in a sequence of embeddings, independent of their axes.

The signal here is when the observation changes, not its starting point or
the units used by the encoder. An episode must have a common sampling period,
a known start of motion and a complete, observed stop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def progress(x, *, method="arc"):
    """Allocate unit mass to the intervals of a nonconstant [.., time, feature] array."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 2 or x.shape[-2] < 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("At least three finite observations are required")
    dx = np.diff(x, axis=-2)
    if method in ("arc", "energy"):
        w = np.square(dx).sum(-1)
        if method == "arc":
            w = np.sqrt(w)
    elif method == "chord":
        # Credit progress along the line from the first observation to the last.
        w = (dx * (x[..., -1:, :] - x[..., :1, :])).sum(-1).clip(min=0)
    else:
        raise ValueError("Unknown way to measure change")
    total = w.sum(-1, keepdims=True)
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("Cannot determine a clock from a constant sequence")
    return w / total


def moments(weights):
    """Mean interval midpoint and standard deviation relative to its mean."""
    w = np.asarray(weights, dtype=np.float64)
    if (
        w.ndim < 1
        or w.shape[-1] < 2
        or not w.size
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or not np.allclose(w.sum(-1), 1.0)
    ):
        raise ValueError("Expected a distribution over at least two intervals")
    time = np.arange(w.shape[-1]) + 0.5
    center = (time * w).sum(-1)
    rms = np.sqrt((w * (time - center[..., None]) ** 2).sum(-1))
    return np.stack([center, rms / center], axis=-1)


def clock(x, *, method="arc"):
    return moments(progress(x, method=method))


def _rows(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a pair of timing coordinates for each observation")
    return a


@dataclass(frozen=True)
class Directions:
    """Estimate two directions from four groups of measured examples.

    Input group order is slow, normal, normal smooth, fast. Their codes are
    0, 2, 3 and 4. To propose smooth slow and smooth fast, add the displacement
    between the two ordinary-speed groups to the plain slow and fast centers.
    """

    centers: np.ndarray

    def __post_init__(self):
        xy = _rows(self.centers).copy()
        if xy.shape != (4, 2):
            raise ValueError("Expected four teaching groups")
        xy.flags.writeable = False
        object.__setattr__(self, "centers", xy)
        if np.linalg.cond(self.basis) > 1e6:
            raise ValueError("Cannot separate rate and shape from these examples")

    @property
    def basis(self):
        slow, ordinary, smooth, fast = self.centers
        return np.stack([(fast - slow) * 0.5, smooth - ordinary])

    def encode(self, points):
        return (_rows(points) - self.centers[1]) @ np.linalg.inv(self.basis)

    def decode(self, xy):
        return _rows(xy) @ self.basis + self.centers[1]

    @property
    def proposals(self):
        xy = self.encode(self.centers)
        base = xy[[0, 1, 3]]
        return np.stack([base, base + xy[2] - xy[1]], axis=1).reshape(6, 2)

    def squared_distances(self, xy):
        return ((_rows(xy)[..., None, :] - self.proposals) ** 2).sum(-1)

    def choice(self, xy):
        return self.squared_distances(xy).argmin(-1)
