"""Represent a single rectangular silhouette with two adjacent rectangles."""

from __future__ import annotations

import numpy as np
import torch

from fiber.orbit.reposition import Rim
from fiber.pro.model import local, rot


def divide(rectangles, across=False):
    """Keep the silhouette, union, reference point and centroid unchanged.

    The input contains two equal boxes for the single rectangle. A small
    internal seam lets the network distinguish one nearby face from two.
    """
    boxes = rectangles.copy()
    equal = (boxes[:, 0] == boxes[:, 1]).all(axis=1)
    r = boxes[equal]
    axis = (r[:, 0, 2:] if not across else -r[:, 0, 2:]).argmax(1)
    i = np.arange(len(r))
    size = r[i, 0, 2 + axis] * 0.5
    r[i, 0, 2 + axis] = r[i, 1, 2 + axis] = size
    r[i, 0, axis] -= size
    r[i, 1, axis] += size
    boxes[equal] = r
    return boxes


class Split(Rim):
    short_axis = False

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.boxes = divide(self.boxes, self.short_axis)


class Across(Split):
    short_axis = True


def guard(rectangles):
    """Put a second box wholly inside the original single rectangle."""
    boxes = rectangles.copy()
    equal = (boxes[:, 0] == boxes[:, 1]).all(axis=1)
    boxes[equal, 1, 2:] = 1.0
    return boxes


class Interior(Rim):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.boxes = guard(self.boxes)


def gains(rectangles):
    """Heuristic for a single bar. Radius of gyration for a uniform rectangle."""
    equal = (rectangles[:, 0] == rectangles[:, 1]).all(1)
    inertia = (rectangles[:, 0, 2:] ** 2).sum(1) / 3
    turn = np.clip(2400.0 / inertia, 1.0, 2.6)
    shift = np.clip(0.96 - 0.06 * turn, 0.81, 0.90)
    return np.where(equal[:, None], np.stack((shift, turn), -1), 1.0)


class Corrected:
    """Apply two geometry-dependent gains to a learned change of pose."""

    def __init__(self, model):
        self.base = model
        self.response = model.response
        self.signs = model.signs
        self.gain = None

    def calibration(self, values):
        v = torch.as_tensor(values, device=self.response.device, dtype=self.response.dtype)
        if self.gain is None:
            self.gain = v.clone()
        else:
            self.gain.copy_(v)

    def advance(self, x, action, boxes):
        y, z, h = self.base.advance(x, action, boxes)
        coeff = self.gain[:, None] if x.ndim == 3 else self.gain
        delta = local(y[..., 4:6], x[..., 4:6])
        yaw = torch.atan2(delta[..., 1], delta[..., 0])
        extra = (coeff[..., 1] - 1) * yaw
        pose = rot(y[..., 4:6], torch.stack([extra.cos(), extra.sin()], -1))
        center = y[..., 2:4] + (coeff[..., :1] - 1) * (y[..., 2:4] - x[..., 2:4])
        return torch.cat([y[..., :2], center, pose, y[..., 6:]], -1), z, h

    def rollout(self, x, actions, boxes):
        sequence = []
        for u in actions.unbind(-2):
            x = self.advance(x, u, boxes)[0]
            sequence.append(x)
        return torch.stack(sequence, -2)


class Inertia(Rim):
    """A sensitivity experiment motivated by the practice motion errors."""

    shape = staticmethod(divide)
    scale = staticmethod(gains)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = Corrected(self.model)
        self.search.model = self.model

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.single = (self.boxes[:, 0] == self.boxes[:, 1]).all(1)
        self.model.calibration(self.scale(self.boxes))
        self.boxes = self.shape(self.boxes)


class Centered(Inertia):
    shape = staticmethod(guard)


class Duplicate(Inertia):
    """Recalibrate predicted motion, keeping the duplicated silhouette."""

    shape = staticmethod(lambda boxes: boxes)


class ShiftOnly(Inertia):
    @staticmethod
    def scale(boxes):
        v = gains(boxes)
        v[:, 1] = 1.0
        return v


class TurnOnly(Inertia):
    @staticmethod
    def scale(boxes):
        v = gains(boxes)
        v[:, 0] = 1.0
        return v
