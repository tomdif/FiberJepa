"""Plan an approach and a withdrawal separately and target buffers at blockers.

Each target is tied to the matching observed object. All decisions below
are functions of positions and orientations. No task ID, scenario template,
reset key, reward or simulator query is available to these functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fiber.multi.policy import wrap


@dataclass(frozen=True)
class Move:
    index: int
    destination: np.ndarray
    temporary: bool
    enter: float
    leave: float
    obstruction: float


def gap(a, b):
    return np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)


def footprint(x, theta, base, angles):
    """Soft intersection cost with the open gripper and a vertical extraction.

    Project neighbors onto the two axes of each possible grasp. Account for
    the greater projected width of a rotated cube and for support below.
    """
    v = x[None, None, :, :] - base[:, None, None, :]
    c = np.cos(angles)[..., None]
    s = np.sin(angles)[..., None]
    across = np.abs(c * v[..., 0] + s * v[..., 1])
    along = np.abs(c * v[..., 1] - s * v[..., 0])
    dyaw = theta[None, None] - angles[..., None]
    edge = 0.02 * (abs(np.sin(dyaw)) + abs(np.cos(dyaw)))
    mask = (v[..., 2] > -0.027) & ~np.eye(len(x), dtype=bool)[:, None, :]
    pad = np.clip((edge + 0.020 - across) / 0.014, 0, 1) * np.clip(
        (edge + 0.049 - along) / 0.014, 0, 1
    )
    return (mask * pad).sum(2)


def nearest(angle, ref, period):
    result = ref + (angle - ref + period / 2) % period - period / 2
    return np.where(abs(result) > 2.97, result - np.sign(result) * period, result)


def clear_site(x, g, i):
    """Maximize distance to both current and future occupancy on the work surface."""
    xy = np.mgrid[0.29:0.565:0.022, -0.305:0.306:0.025].reshape(2, -1).T
    margin = gap(xy, np.vstack((x, g))).min(1)
    distance = np.linalg.norm(xy - x[i, :2], axis=1)
    score = np.minimum(margin, 0.121) - 0.055 * distance
    return np.r_[xy[score.argmax()], 0.02]


def choose(x, theta, g, palm, heading, attempts, failures):
    n = len(x)
    others = ~np.eye(n, dtype=bool)
    dz = x[None, :, 2] - x[:, None, 2]
    over = (gap(x, x) < 0.045) & (dz > 0.025)
    solved = np.linalg.norm(x - g, axis=1) < 0.022
    if solved.all():
        solved[np.linalg.norm(x - g, axis=1).argmax()] = False
    # A stack has to be built from its support. A displaced bottom with a
    # seemingly matched top still needs both objects handled in order.
    under = (gap(g, g) < 0.019) & (abs(g[:, 2, None] - g[None, :, 2] - 0.04) < 0.015)
    base = g[:, 2] < 0.038
    for _ in range(n):
        valid = base | (under & solved[None, :]).any(1)
        keep = solved & valid
        if np.array_equal(keep, solved):
            break
        solved = keep
    dest = g.copy()
    for i in np.flatnonzero(valid & ~base):
        j = int(np.flatnonzero(under[i] & solved)[0])
        dest[i, :2] = 0.9 * x[j, :2] + 0.1 * g[i, :2]
    # An object can only be picked if nothing is sitting on it. An
    # obstruction at or above the destination needs to leave first.
    occupied = others & (gap(dest, x) < 0.055) & (x[None, :, 2] > dest[:, None, 2] - 0.026)
    free = ~over.any(1)
    pending = ~solved & valid
    ready = free & pending & ~occupied.any(1)
    # Favor releasing a currently blocked request, including a lower block
    # in a tower. Splitting the credit avoids chasing crowded regions.
    conflicts = occupied | over
    credit = (conflicts * (pending / (1 + conflicts.sum(1)))[:, None]).sum(0)
    angles = nearest(theta[:, None] + np.array([0.0, np.pi / 2]), heading, np.pi)
    entry = footprint(x, theta, x, angles)
    for age, (j, old, angle) in enumerate(reversed(failures)):
        d = np.linalg.norm(old - x[j])
        entry[j] += (
            1.7 * 0.78**age * np.exp(-0.5 * (d / 0.023) ** 2) * np.cos(angles[j] - angle) ** 4
        )
    entry += 0.055 * np.abs(wrap(angles - heading))
    first = angles[np.arange(n), entry.argmin(1)]
    # The exit axis can change while transporting the cube. The chosen yaw
    # aligns the placed square with the axes of the workspace.
    exits = nearest(np.array([[0.0, np.pi / 2]]), first[:, None], np.pi)
    departure = footprint(x, theta, dest, exits) + 0.04 * np.abs(wrap(exits - first[:, None]))
    last = exits[np.arange(n), departure.argmin(1)]
    cost = entry.min(1) + 0.08 * attempts + 0.25 * np.linalg.norm(x - palm, axis=1) - 0.38 * credit
    temporary = not ready.any()
    if temporary:
        # Walk up from each blocking object to the top that can be removed.
        obstructs = (conflicts & pending[:, None]).any(0)
        obstructs |= (over & obstructs[:, None]).any(0)
        eligible = free & obstructs
        if not eligible.any():
            eligible = free & ~solved
        if not eligible.any():
            eligible = free
        cost = cost + 1.1 * solved
    else:
        eligible = ready
        cost = cost + 0.5 * departure.min(1) + 0.15 * np.linalg.norm(x - dest, axis=1)
    i = int(np.argmin(np.where(eligible, cost, np.inf)))
    if temporary:
        return Move(
            i, clear_site(x, g, i), True, float(first[i]), float(first[i]), float(entry[i].min())
        )
    return Move(i, dest[i], False, float(first[i]), float(last[i]), float(entry[i].min()))
