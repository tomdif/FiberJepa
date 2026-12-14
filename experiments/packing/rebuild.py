"""Full-stack repair for millimetre-scale goal errors.

The controller uses object observations. It never receives the grading
sites, the task name, a public or hidden seed, or a reward.
"""

from __future__ import annotations

import numpy as np

from . import finish


def gap(a, b):
    return np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)


def dependencies(x, side=0.04):
    """Infer a direct support under each elevated object and its ancestors.

    A nearby object that is higher may stand on a different foundation.
    Keep only the nearest lower center at a physically compatible height.
    Output [i,j] means removing i requires moving j first.
    """
    distance = gap(x, x)
    up = x[None, :, 2] - x[:, None, 2]
    candidates = (distance < side) & (np.abs(up - side) < 0.014)
    nearest = np.where(candidates, distance, np.inf).argmin(0)
    direct = candidates & (np.arange(len(x))[:, None] == nearest[None, :])
    over = direct.copy()
    while True:
        indirect = over | (over @ direct)
        if np.array_equal(over, indirect):
            return over
        over = indirect


def priorities(x, g):
    """Build from the lowest inaccurate supporting level up."""
    measured = dependencies(x)
    requested = dependencies(g)
    centered = np.linalg.norm(x - g, axis=1) < finish.TARGET
    # A misplaced foundation invalidates higher levels, even if their
    # individual positions satisfy the tighter declaration threshold.
    supported = ~(requested & ~centered[:, None]).any(0)
    done = centered & supported
    pending = ~done & supported
    occupied = (
        ~np.eye(len(x), dtype=bool) & (gap(g, x) < 0.055) & (x[None, :, 2] > g[:, None, 2] - 0.026)
    )
    free = ~measured.any(1)
    ready = pending & free & ~occupied.any(1)
    blocked = measured | occupied
    if ready.any():
        return ready, False, blocked, pending
    conflict = (blocked & pending[:, None]).any(0)
    # A blocker can itself support a whole stack.
    conflict |= (measured & conflict[:, None]).any(0)
    options = free & conflict
    if not options.any():
        options = free & ~done
    return options, True, blocked, pending


def choose(x, theta, g, palm, heading, attempts, failures):
    from . import routes as r

    eligible, temp, blocked, pending = priorities(x, g)
    if not eligible.any():
        return r.choose(x, theta, g, palm, heading, attempts, failures)
    n = len(x)
    heading_cost = r.nearest(theta[:, None] + np.array([0, np.pi / 2]), heading, np.pi)
    entry = r.footprint(x, theta, x, heading_cost)
    for age, (j, old, angle) in enumerate(reversed(failures)):
        d = np.linalg.norm(old - x[j])
        entry[j] += (
            1.7 * 0.78**age * np.exp(-0.5 * (d / 0.023) ** 2) * np.cos(heading_cost[j] - angle) ** 4
        )
    entry += 0.055 * np.abs(r.wrap(heading_cost - heading))
    first = heading_cost[np.arange(n), entry.argmin(1)]
    exits = r.nearest(np.array([[0.0, np.pi / 2]]), first[:, None], np.pi)
    turn = np.abs(r.wrap(exits - first[:, None]))
    departure = r.footprint(x, theta, g, exits) + 0.04 * turn
    last = exits[np.arange(n), departure.argmin(1)]
    credit = (blocked * (pending / (1 + blocked.sum(1)))[:, None]).sum(0)
    cost = entry.min(1) + 0.08 * attempts + 0.25 * np.linalg.norm(x - palm, axis=1) - 0.38 * credit
    if temp:
        cost += 1.1 * (np.linalg.norm(x - g, axis=1) < finish.TARGET)
    else:
        cost += 0.5 * departure.min(1) + 0.15 * np.linalg.norm(x - g, axis=1)
    i = int(np.where(eligible, cost, np.inf).argmin())
    target = r.clear_site(x, g, i) if temp else g[i].copy()
    return r.Move(
        i,
        target,
        temp,
        float(first[i]),
        float(first[i] if temp else last[i]),
        float(entry[i].min()),
    )


def controller(parent):
    class Rebuild(parent):
        def choose(self, obs, ee, yaw):
            self.x, self.yaw, _, _ = self.reader.decode(obs.image, ())
            m = choose(self.x, self.yaw, self.goal, ee, yaw, self.attempts, self.failures)
            self.block = j = m.index
            self.to = m.destination
            self.buffer = m.temporary
            self.source = np.clip(self.x[j], [0.25, -0.35, 0.02], [0.60, 0.35, 0.35])
            self.turn = m.enter
            self.exit_angle = m.leave
            self.up = float(
                np.clip(max(float(self.x[:, 2].max()), self.to[2]) + 0.083, 0.133, 0.238)
            )
            self.attempts[j] += 1
            self.log.append(
                dict(
                    step=self.i,
                    block=j,
                    temporary=m.temporary,
                    source=self.source.tolist(),
                    dest=self.to.tolist(),
                )
            )

    return Rebuild
