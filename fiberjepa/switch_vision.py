"""Fit action coordinates from two-view recordings of switching events.

Training receives color frames bracketing each event, 3D wrist coordinates,
yaw, and a flag for consecutive events in the same episode. It never receives
the light states, layout, contact labels or the other sensor's observations.
Requires binary, commuting effects, reliable event times, common color polarity
and fixed cameras. No geometric camera calibration is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .switches import binary_inverse, parity


def location_groups(xy, n):
    """Farthest-first centers in the robot plane followed by median updates."""
    x = np.asarray(xy, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() or not 1 <= n <= len(x):
        raise ValueError("Expected finite contact positions in a plane")
    far = np.full(len(x), np.inf)
    c = []
    for _ in range(n):
        j = int(far.argmax())
        if far[j] <= 0:
            raise ValueError("Too few distinct contact locations")
        c.append(x[j])
        far = np.minimum(far, np.linalg.norm(x - x[j], axis=1))
    for _ in range(6):
        ids = np.linalg.norm(x[:, None] - np.asarray(c)[None, :], axis=2).argmin(1)
        if len(np.unique(ids)) != n:
            raise ValueError("Unobserved event")
        c = [np.median(x[ids == k], axis=0) for k in range(n)]
    return ids


def correspondence(reference, other):
    """Find the other sensor's action order using only shared wrist coordinates."""
    a, b = (np.asarray(u, dtype=float) for u in (reference, other))
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] < 2
        or not len(a)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Mismatched contacts")
    d = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
    j = d.argmin(1)
    if sorted(j.tolist()) != list(range(len(j))) or not np.array_equal(
        d.argmin(0)[j], np.arange(len(j))
    ):
        raise ValueError("Contact assignment must be mutual and unique")
    return j


def color(x):
    # The shared polarity convention is a prior. An absent, occluded or
    # neutral pixel casts no vote. Inputs can be full images or selected pixels.
    if x.dtype != np.uint8 or x.shape[-1] != 3:
        raise ValueError("Expected unsigned eight-bit color channels")
    delta = x[..., 0].astype(np.int16) - x[..., 2]
    return np.where(np.abs(delta) >= 50, np.sign(delta), 0).astype(np.float32)


def pool(frames, n):
    """Cluster responsive pixels using agreement only when jointly visible."""
    z = np.asarray(frames).reshape(-1, frames.shape[-1])
    active = np.flatnonzero(np.minimum((z > 0).mean(0), (z < 0).mean(0)) > 0.2)
    x = z[:, active]
    frequent = np.argsort(-np.abs(x).sum(0), kind="stable")
    todo = np.ones(len(active), bool)
    groups = []
    for i in frequent:
        if not todo[i]:
            continue
        idx = np.flatnonzero(todo)
        votes = x[:, idx].T
        together = np.abs(votes) @ np.abs(x[:, i])
        same = (votes @ x[:, i]) > 0.9 * together
        members = idx[same]
        todo[members] = False
        groups.append(active[members])
    groups.sort(key=len, reverse=True)
    if len(groups) < n or len(groups[n - 1]) < 2:
        raise ValueError("Not enough independent responsive pixel groups")
    groups = groups[:n]
    counts = np.asarray([len(g) for g in groups])
    p = np.concatenate(groups)
    read = np.repeat(np.eye(n, dtype=np.float32), counts, axis=0)
    return p, read


def adjacent(votes, consecutive):
    """Two separate observations of each unchanged board, never across a reset."""
    x = np.asarray(votes)
    flag = np.asarray(consecutive)
    if x.ndim != 3 or x.shape[1] != 2 or flag.shape != (len(x) - 1,) or flag.dtype.kind != "b":
        raise ValueError("Expected before and after votes and a Boolean continuity flag")
    y = x.copy()
    left = np.flatnonzero(flag)
    joint = x[left, 1] + x[left + 1, 0]
    y[left, 1] = joint
    y[left + 1, 0] = joint
    return y


def learn_effects(pairs, ids, n):
    product = pairs[:, 0] * pairs[:, 1]
    seen = np.stack([(product[ids == j] != 0).sum(0) for j in range(n)])
    changed = np.stack([(product[ids == j] < 0).sum(0) for j in range(n)])
    return (changed * 2 > seen).astype(np.uint8), seen, changed


@dataclass(frozen=True)
class Sensor:
    shape: np.ndarray
    index: np.ndarray
    readout: np.ndarray
    pose: np.ndarray
    flips: np.ndarray
    inverse: np.ndarray

    def votes(self, images):
        shape = tuple(self.shape)
        x = np.asarray(images)
        if x.ndim < len(shape) or x.shape[-len(shape) :] != shape:
            raise ValueError("Unexpected sensor shape")
        rgb = x.reshape(*x.shape[: -len(shape)], -1, 3)
        return color(rgb[..., self.index, :]) @ self.readout

    def encode(self, images):
        """Binary action coordinates and a visibility flag for every light.

        To keep all trials, a zero vote defaults to positive polarity. Callers
        can decide to ask for another observation using the visibility flag.
        """
        v = self.votes(images)
        return parity(v < 0, self.inverse), v != 0

    def effect(self, votes, press):
        return votes * (1.0 - 2.0 * self.flips[press])


def fit(images, wrist, consecutive, n):
    """Learn one visual sensor. Wrist has columns x, y, z (metres) and yaw."""
    x = np.asarray(images)
    p = np.asarray(wrist)
    if x.ndim != 6 or x.shape[1] != 2 or p.shape != (len(x), 4) or not np.isfinite(p).all():
        raise ValueError("Expected one wrist pose per pair of observations")
    groups = location_groups(p[:, :2], n)
    poses = np.stack([np.median(p[groups == j], axis=0) for j in range(n)])
    rgb = x.reshape(len(x), 2, -1, 3)
    z = color(rgb)
    pixels, readout = pool(z, n)
    v = z[..., pixels] @ readout
    soft, prior_seen, prior_changes = learn_effects(v, groups, n)
    flips, seen, changes = learn_effects(adjacent(v, consecutive), groups, n)
    if not seen.all():
        raise ValueError("Some action and light pairs were never observed")
    inverse = binary_inverse(flips)
    sensor = Sensor(np.asarray(x.shape[2:]), pixels, readout, poses, flips, inverse)
    return sensor, dict(
        raw=soft,
        assignments=groups,
        seen=seen,
        changes=changes,
        raw_seen=prior_seen,
        raw_changes=prior_changes,
    )


def plan(current, goal, other_order):
    """Join two endpoint codes, aligning only by the contact dictionary."""
    a, b = np.asarray(current), np.asarray(goal)
    j = np.asarray(other_order)
    if (
        a.ndim < 1
        or b.ndim < 1
        or a.shape[-1] != b.shape[-1]
        or a.dtype.kind != "b"
        or b.dtype.kind != "b"
        or j.dtype.kind not in "iu"
        or not np.array_equal(np.sort(j), np.arange(a.shape[-1]))
    ):
        raise ValueError("Expected bit vectors and a permutation of event coordinates")
    return a ^ b[..., j]
