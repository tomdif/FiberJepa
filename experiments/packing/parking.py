"""Select temporary placement with enough free space for the next grasp.

No knowledge of the source of a layout, scoring targets or task identity.
"""

from __future__ import annotations

import numpy as np

from . import rebuild


def horizontal(x, g, i):
    """Look throughout the reachable surface, including the narrow outer strips."""
    xy = np.mgrid[0.264:0.5861:0.007, -0.335:0.3351:0.008].reshape(2, -1).T
    # Include both extremes of each axis.
    xy = np.vstack((xy, [0.85, 0.0] - xy))
    gap = rebuild.gap(xy, np.vstack((x, g))).min(1)
    distance = np.linalg.norm(xy - x[i, :2], axis=1)
    score = np.minimum(gap, 0.105) - 0.018 * distance
    pick = score.argmax()
    return np.r_[xy[pick], 0.02], gap[pick]


def platform(x, g, i):
    """A stable, finished, uncovered column can temporarily hold an extra object."""
    z = x[:, 2]
    spacing = rebuild.gap(x, x)
    near = spacing < 0.053
    under = (z[:, None] - z[None, :]) < 0.022
    exposed = (near & under).sum(1) == 1
    requested = rebuild.dependencies(g)
    safe = np.linalg.norm(x - g, axis=-1) < 0.005
    safe &= ~(requested & ~safe[:, None]).any(0)
    suitable = exposed & safe & (z < 0.075) & ~requested.any(1)
    suitable[i] = False
    if not suitable.any():
        return None
    # Prefer low isolated platforms and short carries.
    d = np.linalg.norm(x - x[i], axis=1)
    free = np.where(under & ~np.eye(len(x), dtype=bool), spacing, np.inf).min(1)
    score = np.minimum(free, 0.12) - 0.15 * d - 0.5 * z
    j = int(np.where(suitable, score, -np.inf).argmax())
    return x[j] + [0, 0, 0.04]


def controller(parent, mode):
    if mode not in ("rim", "shelf"):
        raise ValueError("Bad temporary placement")

    class Park(rebuild.controller(parent)):
        def choose(self, obs, ee, yaw):
            from . import routes

            super().choose(obs, ee, yaw)
            if not self.buffer:
                return
            i = self.block
            p, d = horizontal(self.x, self.goal, i)
            q = platform(self.x, self.goal, i) if mode == "shelf" and d < 0.080 else None
            self.to = p if q is None else q
            self.log[-1]["dest"] = self.to.tolist()
            self.exit_angle = float(routes.nearest(0.0, self.turn, np.pi / 2))
            self.up = float(
                np.clip(max(float(self.x[:, 2].max()), self.to[2]) + 0.083, 0.133, 0.238)
            )

    return Park
