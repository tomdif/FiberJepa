"""Measure a gray silhouette, retaining indistinguishable rotations.

The seven outlines and their local origins are known from the public
PAARBench environment. No shape ID, object coordinate or pose enters the
camera pipeline. A fixed catalogue is a substantial prior and restricts
the method to this set of objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Rectangle center and half size relative to the public visual origin.
# The last two are single boxes. Duplicate them in a fixed-size descriptor.
# For +, use two intersecting bars for the distance field.
LABELS = ("T", "L", "Z", "+", "I", "small_tee", "square")
PARTS = np.array(
    [
        [[0, 15, 60, 15], [0, 75, 15, 45]],
        [[20, 40, 20, 40], [40, -20, 40, 20]],
        [[40, 20, 40, 20], [0, -20, 40, 20]],
        [[0, 0, 60, 20], [0, 0, 20, 60]],
        [[0, 0, 20, 80], [0, 0, 20, 80]],
        [[0, 20, 60, 20], [0, 60, 20, 20]],
        [[0, 0, 40, 40], [0, 0, 40, 40]],
    ],
    float,
)
ORDER = np.array([1, 1, 2, 4, 2, 1, 4])
COM = PARTS[:, :, :2].mean(axis=1)
CENTERED = PARTS.copy()
CENTERED[:, :, :2] -= COM[:, None]
ORDERS = np.arange(2, 5)
SIZE = 512 / 224


def moments(points):
    z = points - points.mean()
    powers = z * z
    q2 = (z.real * z.real + z.imag * z.imag).mean()
    norm = np.sqrt(q2)
    return norm, np.array(
        [
            powers.mean() / q2,
            (powers * z).mean() / (q2 * norm),
            (powers * powers).mean() / (q2 * q2),
        ]
    )


def catalogue():
    x = np.arange(-85, 125) + 0.5
    cloud = (x[:, None] + 1j * x[None]).ravel()
    p = np.stack((cloud.real, cloud.imag), -1)
    table = []
    for parts in PARTS:
        mask = (np.abs(p[:, None, :] - parts[:, :2]) < parts[:, 2:]).all(-1).any(-1)
        z = cloud[mask]
        norm, m = moments(z)
        table.append((len(z), z.mean(), norm, m))
    a, c, s, m = zip(*table)  # 3.9 simulator
    return np.array(a), np.array(c), np.array(s), np.array(m)


AREA, MEAN, SCALE, MOMENTS = catalogue()
WEIGHT = np.array([1.0, 1.0, 0.6])


def frame(image):
    """Single 224x224 RGB image. Measurements are in the native 512 units."""
    r, g, b = cv2.split(image)
    blue = cv2.bitwise_and(cv2.inRange(cv2.subtract(b, r), 70, 255), cv2.inRange(r, 0, 142))
    ink = cv2.bitwise_and(
        cv2.inRange(image, (96, 100, 106), (184, 195, 229)), cv2.inRange(cv2.subtract(b, r), 0, 66)
    )
    area = cv2.moments(blue, binaryImage=True)
    point = None
    if area["m00"] >= 5:
        point = (np.array([area["m10"], area["m01"]]) / area["m00"] + 0.5) * SIZE - 0.5
    v, u = np.nonzero(ink)
    if len(u) < 40:
        return point, None
    z = ((u + 0.5) + 1j * (v + 0.5)) * SIZE - 0.5 * (1 + 1j)
    norm, m = moments(z)
    return point, (z.mean(), len(z) * SIZE**2, norm, m)


def solve(measurements, ids):
    """Least squares on complex moments with one local phase refinement."""
    center, area, norm, m = measurements
    candidates = MOMENTS[ids]
    primary = (np.abs(candidates) * WEIGHT).argmax(1)
    k = ORDERS[primary]
    angle = np.angle((m * candidates.conj())[np.arange(len(ids)), primary])
    roots = (angle[:, None] + 2 * np.pi * np.arange(4)) / k[:, None]
    guess = candidates[:, None] * np.exp(1j * ORDERS * roots[..., None])
    slope = 1j * ORDERS * guess
    grad = (WEIGHT * (slope.conj() * (m - guess)).real).sum(-1)
    h = (WEIGHT * np.abs(slope) ** 2).sum(-1)
    roots += np.clip(grad / np.maximum(h, 1.0e-6), -0.17, 0.17)
    guess = candidates[:, None] * np.exp(1j * ORDERS * roots[..., None])
    error = (WEIGHT * np.abs(guess - m) ** 2).sum(-1)
    j = np.argmin(error, 1)
    angle = roots[np.arange(len(j)), j]
    cost = (
        error[np.arange(len(j)), j]
        + (np.log(area / AREA[ids])) ** 2
        + 2 * np.log(norm / SCALE[ids]) ** 2
    )
    return angle, cost


def nearest(theta, prior, order):
    k = order * 0.5 / np.pi
    return theta + np.rint((prior - theta) * k) / k


def position(data, label, theta):
    center = data[0] - MEAN[label] * np.exp(1j * theta)
    return np.array([center.real, center.imag])


@dataclass
class Track:
    """Infer one outline jointly and unwrap subsequent frames from the stream."""

    label: int
    phase: float
    origin: np.ndarray
    point: np.ndarray
    goal: np.ndarray
    target: float
    destination: np.ndarray
    margin: float

    @staticmethod
    def start(initial, goal):
        point, data = frame(initial)
        end, before = frame(goal)
        if before is None and data is None:
            raise ValueError("Both outlines are missing")
        a = np.arange(len(LABELS))
        d0 = data if data is not None else before
        d1 = before if before is not None else data
        th0, c0 = solve(d0, a)
        th1, c1 = solve(d1, a)
        index = np.argsort(c0 + c1)
        i = index[0]
        phase = th0[i]
        target = nearest(th1[i], phase, ORDER[i])
        margin = np.diff((c0 + c1)[index[:2]])[0]
        p = point if point is not None else np.array([256.0, 256.0])
        dest = end if end is not None else p.copy()
        return Track(
            i, phase, position(d0, i, phase), p, position(d1, i, target), target, dest, margin
        )

    def update(self, image, prediction):
        point, data = frame(image)
        if point is not None:
            self.point = point
        else:
            self.point = prediction
        if data is not None:
            angle, _ = solve(data, np.array([self.label]))
            self.phase = nearest(angle[0], self.phase, ORDER[self.label])
            self.origin = position(data, self.label, self.phase)
