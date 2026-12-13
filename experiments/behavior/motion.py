"""Candidate paths to a visible button, for the simulator only."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .forecast import estimate, observe, project_paths
from .perception import left
from .policy import HOME
from .response import forward


def bounds(side):
    lo = np.array(
        [0.46, -2.4, -0.99, -1.49, -0.166 if side == 1 else -0.78, -1.8, -1.55, -2.00, -0.97, -1.5]
    )
    hi = np.array(
        [1.56, -0.41, -0.025, 0.31, 0.78 if side == 1 else 0.166, 1.8, 0.045, 2.0, 1.035, 1.5]
    )
    return lo, hi


def inverse(geometry, center, axis, guess, side, flex=False):
    """Fit a reachable finger center and prefer the requested approach direction."""
    lo, hi = bounds(side)

    hi[0] = 1.15 if flex else 1.07

    def expand(u):
        # The two pitch joints are tightly coupled in the human commands.
        # At a distant target the controller can relax this preference.
        return u if flex else np.r_[u[0], -1.826087 * u[0] + 0.42174, u[1:]]

    def penalty(u):
        q = expand(u)
        p, r = forward(q, geometry)
        elbow = p - 0.18 * r[:, 2]
        pref = (q - guess) * np.array([3, 3, 3, 1, 1, 1, 1, 1, 1, 1])
        return np.r_[
            650 * (p - center),
            13 * (r[:, 2] - axis),
            pref,
            60 * min(elbow[2] - 0.605, 0),
            55 * max(q[0] + q[1] - q[2] - 0.80, 0),
            55 * min(q[0] + q[1] - q[2] - 0.00, 0),
            6 * (q[2] + 0.59),
            *([10 * (1.826087 * q[0] + q[1] - 0.42174)] if flex else []),
        ]

    keep = list(range(10)) if flex else [0, *range(2, 10)]
    return expand(
        least_squares(
            penalty,
            np.clip(guess, lo, hi)[keep],
            bounds=(lo[keep], hi[keep]),
            max_nfev=70,
            gtol=1.0e-6,
            ftol=1.0e-6,
            xtol=1.0e-6,
        ).x
    )


def interp(a, b, length):
    x = np.linspace(0, 1, length + 1)[1:, None]
    return a + (b - a) * (x * x * (3 - 2 * x))


def waypoints(geometry, target, side, depth, flex=False):
    n = np.r_[target.normal, 0.0]
    reach = np.clip(target.normal[0], 0, 1)
    down = np.array([0.0, 0.0, 1.0])
    inward = 0.77 - 0.31 * reach
    axis = -inward * n - np.sqrt(1 - inward**2) * down
    seed = np.array(
        [
            0.88,
            -1.185,
            -0.88,
            -1.07,
            0.04 * side,
            -0.50 * side,
            -1.12,
            -0.41 * side,
            0.95,
            0,
        ]
    )
    # Solve from the button outwards to avoid arm-configuration jumps.
    end = target.button + depth * n - 0.018 * axis
    q3 = inverse(geometry, end, axis, seed, side, flex)
    q2 = inverse(geometry, end + 0.065 * n + 0.019 * down, axis, q3, side, flex)
    q1 = inverse(geometry, end + 0.096 * n + 0.208 * down, axis, q2, side, flex)
    ready = np.array(
        [1.025, -1.45, -0.47, -0.32, 0.31 * side, -0.26 * side, -1.48, 0.1 * side, 0.55, 0]
    )
    return ready, q1, q2, q3


def candidates(start, via, gain, count, side):
    ready, high, pre, end = via
    path = np.concatenate(
        [
            interp(start, ready, 45),
            interp(ready, high, 79),
            interp(high, pre, 77),
            interp(pre, end, 132),
        ]
    )
    n = len(path)
    rng = np.random.default_rng(4183)
    # Fix both the start and the reference actuator endpoint. Vary the route.
    t = np.arange(1, n + 1) / n
    arc = np.sin(np.pi * t[:, None] * np.arange(1, 5)) * (1 - t[:, None])
    w = rng.normal(size=(count, 4, 10)) * np.array([0.035] * 3 + [0.09] * 7)
    w[0] = 0
    w[..., :2] = 0  # Use the same first two trunk commands on all sampled routes.
    lo, hi = bounds(side)
    if np.min(path - lo) < -1.0e-7 or np.min(hi - path) < -1.0e-7:
        raise ValueError("Infeasible reference trajectory")
    # Vanish before the final approach and at active joint limits. Project the
    # free part of each command stream, then scale each joint independently.
    # The linear response is diagonal, so rescaling preserves its endpoint.
    noise = (arc @ w) * np.clip(np.minimum(path - lo, hi - path) / 0.12, 0.0, 1.0)
    noise[:, -140:] *= np.linspace(1.0, 0.0, 140)[None, :, None] ** 3
    noise[:, -96:] = 0.0
    delta = project_paths(noise, np.zeros_like(path), gain)
    room = np.where(delta > 0, hi - path, path - lo)
    ratio = np.divide(room, np.abs(delta), out=np.ones_like(delta), where=np.abs(delta) > 1.0e-12)
    scale = np.clip(ratio.min(1, keepdims=True), 0.0, 1.0)
    return path + delta * scale


def choose(samples, start, model, weights, arm, target, planner, axis_goal):
    q = estimate(start, samples, weights, arm, residual=planner == "fiber")
    p, r = forward(q, model[arm])
    z = r[:, :, :, 2]
    tip = p + 0.018 * z
    n = target.normal

    def penalty(pt, pad):
        d = pt[..., :2] - target.center
        gap = np.maximum.reduce(
            [
                np.abs(d @ n) - 0.075 - pad,
                np.abs(d @ left(n)) - 0.15 - pad,
                pt[..., 2] - 0.655 - pad,
                0.395 - pt[..., 2] - pad,
            ]
        )
        return np.square(np.minimum(gap, 0))

    # Clear the upper edge on approach. Allow contact at the very end.
    through = penalty(tip[:, :-64], 0.018).sum(1)
    for length in (0.055, 0.11, 0.17):
        through += penalty(p - length * z, 0.034).sum(1)
    elbow = p - 0.22 * z
    floor = np.square(np.minimum(p[:, :, 2] - 0.456, 0) * (p[:, :, 0] > 0.24)).sum(1)
    floor += np.square(np.minimum(elbow[:, :, 2] - 0.48, 0)).sum(1)
    err = np.square(tip[:, -1] - axis_goal).sum(1)
    acc = np.diff(samples, n=2, axis=1)
    path_length = np.linalg.norm(np.diff(tip, axis=1), axis=2).sum(1)
    cost = (
        1e5 * through
        + 5e3 * floor
        + 4e5 * err
        + 2e3 * np.square(acc).sum((1, 2))
        + path_length * 40
    )
    return int(np.argmin(cost)), tip, cost


def arm_side(target):
    # At the normal centered stance use the button's facing. For an
    # angled approach use the shoulder brought toward the radio.
    if abs(target.center[1]) > 0.18:
        return 1 if target.center[1] > 0 else -1
    return 1 if target.normal[1] >= 0 else -1


def plan(model, weights, state, target, planner, log):
    side = arm_side(target)
    arm = "left" if side == 1 else "right"
    start = np.clip(observe(state, arm), *bounds(side))
    depth = -0.0075
    from .stance import reach

    r = np.linalg.norm(target.center)
    # Keep the earlier posture on ordinary centered or oblique reaches.
    # On longer straight reaches, let the two pitch joints vary separately.
    flex = abs(target.center[1]) < 0.18 and r > reach(*target.normal) - 0.014
    via = waypoints(model[arm], target, side, depth, flex=flex)
    log("relax pitch", bool(flex), "range", round(r, 3))
    paths = candidates(start, via, weights[arm + "_gain"], 32, side)
    goal = target.button + np.r_[target.normal * depth, 0.0]
    index, tip, cost = choose(paths, start, model, weights, arm, target, planner, goal)
    if planner == "direct":
        index = 0
    log(
        arm,
        "paths",
        len(paths),
        "pick",
        index,
        "tip",
        tip[index, -1].round(4),
        "goal",
        goal.round(4),
        "cost",
        cost[index].round(3),
    )
    q = paths[index]
    log("last", q[-1].round(3), "approach", q[-85].round(3))
    cmd = np.tile(HOME, (len(q), 1))
    cmd[:, 3:6] = q[:, :3]
    k = 7 if side == 1 else 15
    cmd[:, k : k + 7] = q[:, 3:]
    # Brief, slow contact, then withdraw along the same approach.
    return np.concatenate([cmd, np.repeat(cmd[-1:], 12, axis=0), cmd[-2:-108:-1]], axis=0)
