"""Remember observed tabletop geometry relative to a detected radio.

The nearest edge disappears below the camera during an approach. Maintaining
a local map in the handle frame allows a mobile base to sidestep before this
happens. Only the current episode's visible top surface and detector output
enter this controller.
"""

from __future__ import annotations

import numpy as np

from .perception import left
from .table import limit


def frame(x):
    return np.stack((x, left(x)), 1)


def orientation(n):
    return n / max(np.linalg.norm(n), 1.0e-6)


def envelope(points, forward, clearance):
    """Distance to the outermost nearby point along each candidate bearing."""
    if not len(points):
        return np.zeros(len(forward))
    along = -(points @ forward.T)
    lateral2 = (points**2).sum(1, keepdims=True) - along**2
    gap2 = clearance**2 - lateral2
    return np.where(gap2 > 0, along + np.sqrt(np.maximum(0, gap2)), 0).max(0)


def directions(direction, angles):
    return np.column_stack((np.cos(angles), -np.sin(angles))) @ frame(direction).T


def reach(facing, y):
    """Approximate preferred reach from the fitted left and right arm geometry."""
    # The shoulders lie on opposite sides of the trunk and the button is
    # off center. A reflected direction need not have the same reach.
    angles = np.rad2deg(np.arctan2(y, facing))
    radius = [
        0.85,
        0.85,
        0.825,
        0.825,
        0.80,
        0.775,
        0.725,
        0.70,
        0.675,
        0.65,
        0.62,
        0.62,
        0.62,
        0.65,
        0.70,
        0.725,
        0.75,
        0.80,
        0.825,
        0.85,
        0.85,
        0.85,
        0.825,
        0.80,
        0.775,
    ]
    return np.interp(angles, np.arange(-180, 181, 15), radius)


def angled_reach(facing, y):
    """Radial reach after a half-radian turn that brings a shoulder forward.

    The two curves come from the fitted arm model on the same 15 degree
    grid as the centered reach. Prefer the outward arm if both can reach.
    """
    bearing = np.rad2deg(np.arctan2(y, facing))
    grid = np.arange(-180, 181, 15)
    r = np.interp(
        bearing,
        grid,
        [
            0.975,
            0.975,
            0.95,
            0.925,
            0.9,
            0.85,
            0.8,
            0.775,
            0.725,
            0.725,
            0.725,
            0.725,
            0.725,
            0.75,
            0.75,
            0.775,
            0.825,
            0.875,
            0.9,
            0.925,
            0.95,
            0.975,
            0.975,
            0.975,
            0.975,
        ],
    )
    l = np.interp(
        bearing,
        grid,
        [
            0.975,
            0.95,
            0.925,
            0.9,
            0.85,
            0.825,
            0.8,
            0.8,
            0.775,
            0.75,
            0.725,
            0.725,
            0.725,
            0.75,
            0.775,
            0.775,
            0.8,
            0.85,
            0.9,
            0.95,
            0.975,
            0.975,
            1.0,
            0.975,
            0.975,
        ],
    )
    use_left = l - r + np.sign(y) * 0.021 > 0
    return np.where(use_left, l, r), np.where(use_left, 0.5, -0.5)


def relaxed_reach(facing, y):
    """Conservative distances with a soft pitch prior, in meters.

    Interpolate the stricter grid. Allow up to 1.17 m where the fingertip
    can face the button. Leave extra room to come in behind an occlusion.
    """
    angles = np.rad2deg(np.arctan2(y, facing))
    reach_m = [
        1.17,
        1.17,
        1.17,
        1.17,
        1.15,
        1.065,
        0.99,
        0.915,
        0.885,
        0.84,
        0.79,
        0.70,
        0.70,
        0.73,
        0.825,
        0.89,
        0.94,
        1.0,
        1.055,
        1.13,
        1.17,
        1.17,
        1.17,
        1.17,
        1.17,
    ]
    return np.interp(angles, np.arange(-180, 181, 15), reach_m)


def perimeter(points):
    """Complete the rectangular tabletop through short occlusions at a corner."""
    if len(points) < 130:
        return points[:0]
    angle = np.arange(45) * np.pi / 90
    axes = np.stack([np.cos(angle), np.sin(angle)])
    along = points @ axes
    across = points @ np.stack([-axes[1], axes[0]])
    best = np.argmin(np.ptp(along, axis=0) * np.ptp(across, axis=0))
    basis = frame(axes[:, best])
    local = points @ basis
    low = local.min(0)
    high = local.max(0)
    extent = high - low
    if extent.min() < 0.31 or extent.max() > 1.92 or len(points) * 0.03**2 < 0.40 * extent.prod():
        return points[:0]
    u = np.linspace(0, 1, 81)
    v = np.zeros_like(u)
    xy = np.column_stack((np.r_[u, u, v, v + 1], np.r_[v, v + 1, u, u]))
    if (low > 0.09).any() or (high < -0.09).any():
        return points[:0]
    return (low + xy * extent) @ basis.T


class Approach:
    def __init__(self):
        self.grid = np.zeros((139, 139), np.int16)
        self.bearing = None
        self.swept = 0
        self.motion = 0
        self.sense = 0
        self.last = None
        self.count = 0
        self.progress = []
        self.committed = 0
        self.detours = 0
        self.direction = 1
        self.previous = None
        self.sweep_start = None
        self.phase = 0.0
        self.last_view = None
        self.boundary = np.empty((0, 2))
        self.centered = None
        self.turn_to = 0.0
        self.oblique = 0.0

    def update(self, top, target):
        """Discretize visible points at 30 mm. Align the handle up to a half turn."""
        direction = target.normal.copy()
        if self.bearing is not None and self.bearing @ direction < 0:
            direction *= -1
        self.bearing = direction
        axes = frame(direction)
        if top is not None and target.size[0] > 0.17:
            uv = (top - target.center) @ axes
            ij = np.rint(uv * (1.0 / 0.03)).astype(int) + 69
            self.grid[ij[:, 0], ij[:, 1]] += 1
            self.count += 1
        # Suppress maps built on a single partial or inaccurate detection.
        support = min(5, max(1, (self.count + 1) // 4))
        cells = np.column_stack(np.where(self.grid >= support))
        points = (cells - 69) * 0.03
        if self.count % 8 == 3:
            self.boundary = perimeter(points)
        return np.vstack((points, self.boundary)) @ axes.T

    def navigate(self, top, target, normal, retry, dt, log):
        v = target.center
        x, y = v
        distance = np.linalg.norm(v)
        points = self.update(top, target)
        direction = orientation(v)
        yaw = np.arctan2(y, x)
        if distance < 0.45 or abs(yaw) > 0.47:
            return np.array([-0.10 if distance < 0.45 else 0, 0, np.clip(yaw * 1.2, -0.55, 0.55)])
        aligned = orientation(normal)
        # Distance and the bearing in the handle frame reveal a failed
        # sidestep, even if the camera remains centered during the turn.
        current = direction @ frame(self.bearing)
        if self.last_view is not None:
            c, s = current @ frame(self.last_view)
            self.phase -= float(np.arctan2(s, c))
        self.last_view = current
        self.progress = (self.progress + [v @ frame(self.bearing)])[-12:]
        angles = np.arange(-35, 36) * (np.pi / 36)
        ahead = directions(direction, angles)
        face = ahead @ aligned
        aside = ahead[:, 0] * aligned[1] - ahead[:, 1] * aligned[0]
        space = envelope(points, ahead, 0.334)
        standoff = np.maximum(space, np.where(face < -0.36, 0.72, 0.62))
        center = reach(face, aside)
        oblique, offset = angled_reach(face, aside)
        self.centered = center[35]
        self.turn_to = offset[35]
        self.oblique = oblique[35]
        relaxed = relaxed_reach(face, aside)
        possible = np.maximum(np.maximum(center, oblique - 0.014), relaxed)
        risk = (
            0.39 * np.abs(angles)
            + 0.105 * (standoff > center - 0.015)
            + 0.34 * (face + 0.35).clip(0)
            + 0.13 * (standoff > oblique - 0.018)
            + 3.5 * (face - 0.66).clip(0)
            + 13.0 * (standoff - possible + 0.02).clip(0)
            + 0.47 * (standoff - 0.69).clip(0)
        )
        if self.sense:
            risk += 0.65 * (angles * self.sense < -0.025)
        if retry and self.swept < 100:
            risk += 1.1 * (0.66 - np.abs(angles)).clip(0)
        # Replan a blocked orbit. A sideways command that has produced
        # almost no displacement for two seconds usually faces furniture.
        stopped = len(self.progress) == 12 and np.ptp(self.progress, axis=0).max() < 0.055
        # A finger can reach the nominal button coordinate from behind
        # while the radio itself blocks the approach.
        stranded = distance > max(0.743, possible[35] + 0.018) or face[35] > 0.68
        if stopped and stranded:
            if self.motion:
                self.direction = -(self.sense or 1)
            else:
                distant = risk + 3.2 * (0.91 - np.abs(angles)).clip(0)
                self.direction = 1 if angles[distant.argmin()] > 0 else -1
                if face[35] > 0.58 and abs(aside[35]) > 0.30 and distance < 1.1:
                    self.direction = 1 if aside[35] > 0 else -1
                if self.previous is not None and self.detours >= 2:
                    self.direction = -self.previous
            self.previous = self.direction
            self.detours += 1
            self.progress = []
            self.swept = 0
            self.sense = self.direction
            self.committed = 1
            self.sweep_start = self.phase
        # Keep a detour until the view actually changes. A countdown can
        # expire halfway around a long table and return to the same dead end.
        if self.committed:
            travelled = (self.phase - self.sweep_start) * self.direction
            reached_side = face[35] < 0.66 and standoff[35] <= possible[35] + 0.008
            if (reached_side and travelled > 0.24) or abs(travelled) > 5.7:
                self.committed = 0
                self.swept = 0
            else:
                self.committed += dt
                risk += 70.0 * (0.52 - angles * self.direction).clip(0)
        pick = np.argmin(risk)
        turn = angles[pick]
        near = len(points) > 20 and distance < (2.12 if self.sense else 1.88) and self.count >= 2
        if not (near or self.committed):
            turn = 0.0
        off = 35
        if abs(turn) > 0.064 and ((near and self.swept < 660) or self.committed):
            self.sense = 1 if turn > 0 else -1
            self.swept += dt
            swing = np.clip(turn * distance, -0.32, 0.32)
        else:
            swing = 0.0
        want = standoff[off] + (0.095 if swing else 0.0)
        vel = np.clip((distance - want) * 1.68, -0.185, 0.36) * direction + swing * left(direction)
        gap = 10.0
        if len(points):
            uv = points + v
            r = np.linalg.norm(uv, axis=-1)
            gap = np.min(r)
            inward = orientation(uv[r < gap + 0.04].mean(0))
            vel = limit(vel, gap, inward, 0.402 if swing else 0.323)
            if swing and gap < 0.455 and inward @ direction > 0.0:
                # At a corner the target direction can point along an edge.
                # Keep moving tangentially around the obstacle even when the
                # velocity projection has removed the sideways command.
                tangent = np.sign(swing) * left(inward)
                vel += tangent * max(0.0, min(0.23, abs(swing)) - vel @ tangent)
                swing = vel @ left(direction)
        spin = np.clip(1.65 * yaw - 0.64 * swing / max(distance, 0.55), -0.55, 0.55)
        self.motion = int(abs(turn) > 0.064 and abs(swing) > 0.0)
        self.last = (turn, want, gap, possible[off])
        log(
            "stance",
            np.round(self.last, 3),
            len(points),
            self.swept,
            self.detours,
            self.committed,
            "angle",
            round(self.phase, 2),
            "cmd",
            np.round(np.r_[vel, spin], 3),
        )
        return np.r_[vel, spin]
