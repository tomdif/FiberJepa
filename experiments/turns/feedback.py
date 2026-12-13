"""Adjust a short-horizon model with only the previous prediction and next image.

The correction fits two scalar coefficients within each episode. All
history is reset before a new task. No grade or simulator state enters.
"""

from __future__ import annotations

import numpy as np

from .geometry import Inertia, gains


def difference(a, b):
    """Two translation components and a wrapped angle relative to b."""
    return np.c_[a[:, :2] - b[:, :2], (a[:, 2] - b[:, 2] + np.pi) % (2 * np.pi) - np.pi]


class Calibration:
    """Ridge regression around a fixed prior with an influence limit per command."""

    def __init__(self, prior, strength=4.0):
        self.prior = prior
        self.xy = np.zeros_like(prior)
        self.xx = np.zeros_like(prior)
        self.strength = strength

    def correct(self, prediction, measured):
        # Scale by a moderate motion. Near-zero contact provides little
        # information and large errors can be caused by a change of face.
        q = prediction / np.array([13.0, 13.0, 0.26])
        y = measured / np.array([13.0, 13.0, 0.26])
        xy = np.column_stack(((q[:, :2] * y[:, :2]).sum(-1), q[:, 2] * y[:, 2]))
        xx = np.column_stack(((q[:, :2] ** 2).sum(-1), q[:, 2] ** 2))
        # Bound each innovation, including sudden contour tracking changes.
        influence = np.minimum(1.0 / np.maximum(1, xx), 0.8 / np.maximum(0.8, np.abs(xy - xx)))
        self.xx += xx * influence
        self.xy += xy * influence
        factor = (self.xy + self.strength) / (self.xx + self.strength)
        return self.prior * np.clip(factor, (0.73, 0.68), (1.25, 1.46))


class Feedback(Inertia):
    """Use predictive tracking's existing one-step forecast. No extra proposals."""

    strength = 4.0

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.online = Calibration(self.model.gain.cpu().numpy().astype(float), self.strength)
        self.values = self.online.prior.copy()

    def observe(self, images):
        # The tracker currently holds the previous action's prediction.
        # Only one-box families are eligible. Their origin equals the center.
        prior = np.array([[*r.origin, r.phase] for r in self.tracks])
        x, g = super().observe(images)
        pose = np.array([[*r.origin, r.phase] for r in self.tracks])
        if self.tick:
            relative = self.online.prior / self.values
            predicted = difference(prior, self.initial) * relative[:, [0, 0, 1]]
            observed = difference(pose, self.initial)
            update = self.online.correct(predicted, observed)
            self.values = np.where(self.single[:, None], update, 1.0)
            self.model.calibration(self.values)
        self.initial = pose
        return x, g


class Light(Feedback):
    strength = 1.0


class Neutral(Feedback):
    """Start from the raw one-step motion forecast for single boxes."""

    strength = 1.0

    @staticmethod
    def scale(boxes):
        return np.ones_like(gains(boxes))
