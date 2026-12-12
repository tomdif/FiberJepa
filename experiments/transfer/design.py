"""Geometry, episode sampling and hold scoring shared with the offline verifier."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

N = 240
STEPS = 25
HOLD = 10
POSITION = 20.0
ANGLE = math.radians(20.0)
SEEDS = (0, 42, 3072)
METHODS = ("fiber", "chord", "smooth", "static")
RNG = 162783041
DEV_RNG = 35046842
PROPOSAL_RNG = 98257
BOOT_RNG = 906324
DRAWS = 20000
CHUNK = 40
BUDGET = dict(n=192, h=14, keep=8, iters=2, scale=30.0, jitter=0.205)
VIEWS = ("original", "A", "B")


def rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s], [s, c]])


def planar(vectors, angle):
    """Rotate one or many planar vectors, with angles in radians."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack((c * x - s * y, s * x + c * y), -1)


def wrap(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Body:
    """Two homogeneous rectangles, with a common edge and no overlapping area."""

    width: int
    height: int
    lower_width: int
    lower_height: int
    offset: int

    @property
    def boxes(self):
        w, h, v, d, x = self.width, self.height, self.lower_width, self.lower_height, self.offset
        return np.array([[0, h / 2, w / 2, h / 2], [x, h + d / 2, v / 2, d / 2]], dtype=np.float64)

    @property
    def area(self):
        return 4 * np.prod(self.boxes[:, 2:], axis=1)

    @property
    def com(self):
        return np.average(self.boxes[:, :2], axis=0, weights=self.area)

    @property
    def inertia(self):
        # Parallel axis theorem. Mass of each rectangle is its share of total area.
        b = self.boxes
        radii2 = ((b[:, :2] - self.com) ** 2).sum(1) + (b[:, 2:] ** 2).sum(1) / 3
        return float(np.average(radii2, weights=self.area))

    @property
    def corners(self):
        b = self.boxes
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return (b[:, None, :2] + signs * b[:, None, 2:]).reshape(8, 2)

    def valid_pose(self, view):
        a = view[..., 2]
        corners = planar(self.corners - self.com, a[..., None]) + view[..., None, :2]
        return np.all((corners >= 8) & (corners <= 503), axis=(-1, -2))

    def valid_pusher(self, point, view):
        local = planar(point - view[..., :2], -view[..., 2]) + self.com
        gap = np.maximum(np.abs(local[..., None, :] - self.boxes[:, :2]) - self.boxes[:, 2:], 0.0)
        return np.linalg.norm(gap, axis=-1).min(-1) >= 17.0

    def description(self):
        return {
            **asdict(self),
            "com": self.com.tolist(),
            "inertia": self.inertia,
            "area": float(self.area.sum()),
            "mass": 1.0,
        }


BODIES = {
    "tee": Body(120, 30, 30, 90, 0),
    "mallet": Body(88, 45, 26, 90, 0),
    "elbow": Body(120, 30, 30, 90, -45),
    "step": Body(100, 36, 60, 45, 50),
}


@dataclass(frozen=True)
class Camera:
    roll: int
    axis: int
    tilt: int
    distance: int
    scale: float
    shift_x: int
    shift_y: int

    def projection(self):
        # Center the plane. Rotate into the chosen tilt frame, tilt in 3-D,
        # rotate back with the prescribed roll and divide by optical depth.
        if self.distance == 0:
            return np.eye(3)
        phi = math.radians(self.tilt)
        R = rotation(-self.axis)
        basis = rotation(self.axis + self.roll) @ np.diag([1.0, math.cos(phi)]) @ R
        m = np.eye(3)
        m[:2, :2] = self.scale * basis
        m[2, :2] = R[1] * math.sin(phi) / self.distance
        first, last = np.eye(3), np.eye(3)
        first[:2, 2] = -255.5
        last[:2, 2] = [255.5 + self.shift_x, 255.5 + self.shift_y]
        return last @ m @ first

    def project(self, points):
        points = np.asarray(points)
        matrix = self.projection()
        h = points @ matrix[:, :2].T + matrix[:, 2]
        return h[..., :2] / h[..., 2:]


CAMERAS = {
    "original": Camera(0, 0, 0, 0, 1.0, 0, 0),
    "A": Camera(10, 0, 12, 1800, 0.81, -7, 8),
    "B": Camera(-21, 90, -25, 1400, 0.71, 5, -6),
}


def sample(n=N, seed=RNG):
    """Rows store [pusher x,y, center x,y, angle] at the start and goal."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def scene():
        while True:
            poses = rng.uniform([8, 8, 0], [503, 503, 2 * np.pi], size=(512, 3))
            safe = np.logical_and.reduce([b.valid_pose(poses) for b in BODIES.values()])
            for view in poses[safe]:
                while True:
                    p = rng.uniform(22, 489, size=2)
                    if all(b.valid_pusher(p, view) for b in BODIES.values()):
                        break
                yield np.concatenate([p, view])

    stream = scene()
    pool = []
    while len(pool) < n:
        start, goal = next(stream), next(stream)
        d = np.linalg.norm(goal[2:4] - start[2:4])
        turn = abs(wrap(goal[4] - start[4]))
        if d >= 2 * POSITION or turn >= 2 * ANGLE:
            pool.append([start, goal])
    result = np.asarray(pool, dtype="<f4")
    validate(result, n)
    return result


def validate(table, n=N):
    if table.shape != (n, 2, 5) or not np.isfinite(table).all():
        raise ValueError("Incomplete or invalid task table")
    if len(np.unique(table.reshape(n, -1), axis=0)) != n:
        raise ValueError("Duplicate task")
    pairs = table.astype(np.float64)
    p, view = pairs[..., :2], pairs[..., 2:]
    if np.min(p) < 22 or np.max(p) > 489:
        raise ValueError("Pusher crosses a wall at reset")
    for body in BODIES.values():
        if not body.valid_pose(view).all() or not body.valid_pusher(p, view).all():
            raise ValueError("Shape clearance failed")
    delta = view[:, 1] - view[:, 0]
    if np.any(
        (np.linalg.norm(delta[:, :2], axis=1) < 2 * POSITION)
        & (np.abs(wrap(delta[:, 2])) < 2 * ANGLE)
    ):
        raise ValueError("Start is too near goal")


def attainment(position, angle):
    """First entry and first completed hold, using -1 for an unmet condition."""
    if position.shape != angle.shape or position.ndim != 2 or position.shape[1] != STEPS:
        raise ValueError("Expected one measurement per case and command")
    if not np.isfinite(position).all() or not np.isfinite(angle).all():
        raise ValueError("Nonfinite grader measurement")
    ok = (position <= POSITION) & (angle <= ANGLE)
    entry = np.where(ok.any(1), ok.argmax(1) + 1, -1)
    holds = np.lib.stride_tricks.sliding_window_view(ok, HOLD, axis=1).all(-1)
    hit = np.where(holds.any(1), holds.argmax(1) + HOLD, -1)
    return entry, hit
