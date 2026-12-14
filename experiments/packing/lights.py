"""Route through a learned event space with a frozen cube-trained arm model."""

from __future__ import annotations

import numpy as np

from fiberjepa import reflections

from . import lights_fit as fit
from . import protocol as p

ARMS = ("fiber", "affine", "linear", "bits")
STAGES = ("observe", "approach", "press", "lift")
CAP = 1000


def make():
    from importlib import metadata

    import ogbench

    for k, v in p.VERSIONS.items():
        p.check(metadata.version(k) == v, "Runtime drift " + k)
    env = ogbench.make_env_and_datasets("puzzle-4x6-play-oraclerep-v0", env_only=True)
    p.check(env._max_episode_steps == CAP, "Wrong board budget")
    return env


def reset(env, seed, t):
    import random
    from unittest.mock import patch

    from gymnasium.utils import seeding

    ordinary = seeding.np_random
    sequence = np.random.SeedSequence([seed, 714926]).generate_state(5)
    count = []

    def seeded(seed=None):
        if seed is None:
            seed = int(sequence[len(count)])
            count.append(seed)
        return ordinary(seed)

    np.random.seed(seed)
    random.seed(seed)
    with patch.object(seeding, "np_random", seeded):
        x, info = env.reset(seed=seed, options={"task_id": t})
    y = info["goal"]
    p.check(
        len(count) == 5 and x.shape == (115,) and y.shape == (24,) and np.isin(y, [0, 1]).all(),
        "Changed observations",
    )
    return x, y


def explicit(start, goal, flip):
    """Solve a learned table of changes by binary elimination. Return a minimum-size solution."""
    a = np.column_stack([flip.T, np.asarray(start) != np.asarray(goal)]).astype(bool)
    n = len(a)
    pivots = []
    top = 0
    for k in range(n):
        candidates = np.flatnonzero(a[top:, k])
        if len(candidates):
            j = int(candidates[0] + top)
            a[[top, j]] = a[[j, top]]
            mask = a[:, k].copy()
            mask[top] = False
            a[mask] ^= a[top]
            pivots.append(k)
            top += 1
    if a[top:, -1].any():
        return None
    free = [j for j in range(n) if j not in pivots]
    p.check(len(free) < 16, "Large null space")
    solutions = []
    for m in range(2 ** len(free)):
        v = np.zeros(n, bool)
        for j, k in enumerate(free):
            v[k] = bool((m >> j) & 1)
        v[pivots] = a[:top, -1] ^ ((a[:top, :n].astype(np.int32) @ v.astype(np.int32)) % 2 == 1)
        solutions.append(tuple(int(j) for j in np.flatnonzero(v)))
    return min(solutions, key=lambda x: (len(x), x))


class Planner:
    def __init__(self, method):
        from .control import Feedback

        p.check(method in ARMS, "Unknown arm response")
        self.method = method
        self.act = Feedback(fit.SIZE, "fiber" if method == "bits" else method)
        self.fit = fit.verify()[0]
        self.cache = {}
        self.reset()

    def reset(self):
        self.act.reset()
        self.act.x = self.fit["pose"]
        self.act.yaw = self.fit["yaw"]
        self.act.stage = "approach"
        self.stage = "observe"
        self.choice = 0
        self.time = 0
        self.start = None
        self.before = None
        self.pending = None
        self.misses = 0
        self.changes = 0
        self.unexpected = 0
        self.decisions = 0

    def plan(self, actual, goal):
        key = actual.tobytes(), goal.tobytes()
        if key not in self.cache:
            q = self.fit["basis"]
            if self.method == "bits":
                result = explicit(actual, goal, self.fit["bit_change"])
            else:
                result = reflections.solve(
                    self.fit["operators"], fit.encode(actual, q), fit.encode(goal, q)
                )
            self.cache[key] = result
        return self.cache[key]

    def move(self, stage):
        self.stage = stage
        self.time = 0

    def update(self, bits):
        if self.before is not None and not np.array_equal(bits, self.before):
            self.changes += 1
            q = self.fit["basis"]
            if self.method == "bits":
                expected = self.before ^ self.fit["bit_change"][self.choice]
            else:
                predicted = fit.encode(self.before, q) @ self.fit["operators"][self.choice]
                expected = predicted @ q.T < 0
            if not np.array_equal(bits, expected):
                self.unexpected += 1
                self.pending = None
            elif self.pending is not None and self.choice in self.pending:
                self.pending.remove(self.choice)
            else:
                self.pending = None
            self.move("lift")
        self.before = bits

    def __call__(self, x, goal):
        arm = x[:19].astype(np.float32)
        pos = arm[12:15].astype(float) * 0.1 + [0.425, 0, 0]
        bits, _ = fit.switches(x)
        self.update(bits)
        if self.stage == "observe":
            if not self.pending:
                s = self.plan(bits, goal)
                # A board outside the learned orbit gets a probing move.
                self.pending = list(s) if s else [self.decisions % fit.SIZE]
            self.choice = min(
                self.pending, key=lambda j: (np.linalg.norm(pos[:2] - self.act.x[j, :2]), j)
            )
            self.act.block = self.choice
            self.decisions += 1
            self.move("approach")
        j = self.choice
        contact = self.act.x[j]
        heading = self.act.yaw[j]
        hover = contact + [0, 0, 0.063]
        target = hover
        speed = 0.94
        if self.stage == "approach":
            if (
                np.linalg.norm(pos[:2] - hover[:2]) < 0.006 and pos[2] > 0.164 and arm[17] > 2.4
            ) or self.time >= 55:
                self.move("press")
        if self.stage == "press":
            target = contact - [0, 0, 0.011]
            speed = 0.75
            if self.time >= 19:
                self.misses += 1
                self.move("lift")
        if self.stage == "lift":
            target = hover
            if pos[2] >= 0.164 or self.time >= 24:
                self.move("observe")
        self.time += 1
        return self.act.control(arm, target, float(heading), 0.48, speed)


def episode(env, seed, t, policy=None, tape=None):
    x, g = reset(env, seed, t)
    initial = x.copy()
    if policy is not None:
        policy.reset()
    actions = []
    choices = []
    past = fit.switches(x)[0]
    history = [past.copy()]
    changes = []
    for k in range(CAP):
        if policy is not None:
            u = np.clip(policy(x.copy(), g.copy()), -1, 1).astype(np.float32)
            choices.append(
                [
                    policy.choice,
                    STAGES.index(policy.stage),
                    policy.decisions,
                    policy.misses,
                    policy.unexpected,
                ]
            )
        else:
            u = tape[k].copy()
        actions.append(u)
        x, ok, stop = p.step(env, u)
        now = fit.switches(x)[0]
        p.check(ok == np.array_equal(now, g), "Inconsistent goal")
        if not np.array_equal(past, now):
            history.append(now.copy())
            changes.append(k + 1)
        past = now
        if stop:
            break
    p.check(stop and (ok or len(actions) == CAP), "Early termination")
    if policy is not None:
        policy.update(now)
    row = dict(
        seed=seed,
        initial=initial,
        end=x,
        goal=g,
        solved=ok,
        length=len(actions),
        actions=np.stack(actions),
        count=len(changes),
        when=np.asarray(changes, dtype=np.int32),
        history=np.stack(history),
    )
    if policy is not None:
        row.update(
            choices=np.asarray(choices, dtype=np.int32),
            misses=policy.misses,
            unexpected=policy.unexpected,
            decisions=policy.decisions,
        )
    return row


def pilot():
    env = make()
    for m in ("fiber", "affine"):
        policy = Planner(m)
        for t in range(1, 6):
            seed = p.seed_for(p.GROUPS[0], t, 0, "development")
            r = episode(env, seed, t, policy)
            bits = fit.switches(r["initial"])[0]
            plan = policy.plan(bits, r["goal"])
            print(
                m,
                t,
                len(plan) if plan is not None else -1,
                *(r[k] for k in ("solved", "length", "count", "misses", "unexpected")),
                flush=True,
            )


if __name__ == "__main__":
    pilot()
