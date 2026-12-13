"""Build reachable image goals independently of the archive and tested agents.

Each retained task includes its own 25-command solution. Generation and
verification run separately from control and never query a learned model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .transcript import DOCS, check, sha

GROUPS = ("translate", "rotate", "return", "avoid")
SETS = {"practice": (891509, 64), "new": (20116641, 256)}
LENGTH = 25
DIRECTORY = DOCS / "arrangements"
CACHE = Path("scratch/arrangements")


def unit(a):
    return np.array([np.cos(a), np.sin(a)])


def gap(first, last):
    d = last - first
    turn = float(np.degrees(np.abs(np.arctan2(np.sin(d[4]), np.cos(d[4])))))
    return float(np.linalg.norm(d[:2])), float(np.linalg.norm(d[2:4])), turn


def reset(env, seed, initial, goal):
    env.reset(seed=int(seed), options={"state": initial.copy(), "goal_state": initial.copy()})
    check(np.allclose(env._get_obs(), initial, rtol=0, atol=1e-8), "Unstable initial state")
    env._set_goal_state(goal.copy())


def witness(env, seed, initial, path, goal):
    reset(env, seed, initial, goal)
    first = env.render().copy()
    hit = 0
    for i, u in enumerate(path):
        obs, _, done, truncated, _ = env.step(u.astype(np.float64))
        check(not truncated, "Truncated")
        if done and not hit:
            hit = i + 1
    check(hit and done and np.allclose(obs["state"], goal, rtol=0, atol=1e-8), "Goal replay")
    return first, env.render().copy(), hit


def plan(rng, kind):
    p = rng.uniform(201, 311, size=2)
    theta = rng.uniform(0, np.pi * 2)
    phi = rng.uniform(0, np.pi * 2)
    normal = unit(phi)
    side = unit(phi + np.pi / 2)
    radius = rng.uniform(150, 181)
    a = p + radius * normal
    if kind == "avoid":
        delta = rng.choice([-1, 1]) * rng.uniform(2.85, 3.44)
        points = [p + radius * unit(phi + delta * k / 4) for k in (1, 2, 3, 4)]
        durations = [6, 6, 6, 7]
    else:
        sign = rng.choice([-1, 1])
        offset = rng.uniform(-27, 27) if kind == "translate" else sign * rng.uniform(15, 68)
        center = p + offset * side
        bend = sign * rng.uniform(-55, 55)
        approach = center + rng.uniform(68, 99) * normal
        finish = center - rng.uniform(57, 137) * normal + bend * side
        if kind == "return":
            leave = a
        else:
            leave = finish + rng.uniform(42, 100) * unit(phi + rng.uniform(-np.pi, np.pi))
        points = [approach, finish, leave]
        durations = [6, 9, 10]
    if np.min([a, *points]) < 25 or np.max([a, *points]) > 487:
        return None
    u = np.concatenate(
        [
            np.tile((y - x) / (40.7 * n), (n, 1))
            for x, y, n in zip([a, *points[:-1]], points, durations, strict=True)
        ]
    )
    check(u.shape == (LENGTH, 2), "Generator length")
    if np.max(np.abs(u)) > 1.0:
        return None
    return np.r_[a, p, theta, 0.0, 0.0], u.astype(np.float32)


def accept(kind, initial, goal):
    finger, shift, turn = gap(initial, goal)
    if kind == "avoid":
        return finger >= 250 and shift < 0.01 and turn < 0.01
    if kind == "rotate":
        return finger >= 85 and turn >= 60
    if kind == "return":
        return finger <= 15 and (shift >= 70 or turn >= 60)
    if kind == "translate":
        return finger >= 85 and shift >= 95 and turn <= 45
    raise ValueError(kind)


def try_case(env, seed, kind, initial, path):
    reset(env, seed, initial, initial)
    if env.n_contact_points:
        return
    for u in path:
        ob, _, _, _, _ = env.step(u.astype(np.float64))
        if kind == "avoid" and env.n_contact_points:
            return
    goal = ob["state"]
    if not accept(kind, initial, goal):
        return
    if kind == "avoid":
        reset(env, seed, initial, goal)
        chord = path.astype(np.float64).mean(0)
        touched = False
        for _ in range(LENGTH):
            obs, _, hit, _, _ = env.step(chord)
            touched |= env.n_contact_points > 0
            if hit:
                return
        _, dist, turn = gap(initial, obs["state"])
        if not touched or (dist < 40 and turn < 35):
            return
    first, last, hit = witness(env, seed, initial, path, goal)
    check(first.shape == last.shape == (224, 224, 3), "Frame dimension")
    return (
        dict(
            kind=kind,
            seed=int(seed),
            initial=initial.tolist(),
            goal=goal.tolist(),
            path=path.tolist(),
            reached=hit,
            frames=[sha(first.tobytes()), sha(last.tobytes())],
        ),
        first,
        last,
    )


def generate(env, seed, count):
    result = []
    for j, kind in enumerate(GROUPS):
        rng = np.random.default_rng([seed, j])
        n = 0
        for i in range(200 * count):
            sample = plan(rng, kind)
            if sample is None:
                continue
            case = try_case(env, rng.integers(1, 2**31), kind, *sample)
            if case is not None:
                result.append(case)
                n += 1
                if n == count:
                    break
        check(n == count, "Not enough cases")
        print(kind, n, i + 1, flush=True)
    return result


def validate(rows, panel):
    seed, count = SETS[panel]
    check(len(rows) == count * len(GROUPS), "Panel size")
    starts = set()
    for j, row in enumerate(rows):
        s, g, u = [np.asarray(row[k]) for k in ("initial", "goal", "path")]
        kind = row["kind"]
        check(GROUPS[j // count] == kind and s.shape == g.shape == (7,), "Group")
        check(accept(kind, s, g) and np.isfinite(s + g).all(), "Invalid task")
        check(u.shape == (LENGTH, 2) and np.abs(u).max() <= 1.0, "Witness")
        check(np.array_equal(u, u.astype(np.float32)), "Command precision")
        check(1 <= row["reached"] <= LENGTH and all(len(x) == 64 for x in row["frames"]), "Goal")
        starts.add(tuple(s))
    check(len(starts) == len(rows), "Repeated arrangement")


def source(panel):
    return DIRECTORY / (panel + ".jsonl")


def read_cases(panel):
    rows = [json.loads(line) for line in source(panel).read_text().splitlines()]
    validate(rows, panel)
    return rows


def build(panel, write, offline):
    if offline:
        check(not write, "Cannot generate offline")
        read_cases(panel)
        return
    import cv2

    from fiber.evaluate import close_env, make_env

    cv2.setNumThreads(1)
    sim = make_env("pusht")
    try:
        values = generate(sim, *SETS[panel])
    finally:
        close_env(sim)
    rows, first, last = zip(*values, strict=True)
    validate(rows, panel)
    file = source(panel)
    data = "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in rows)
    if write:
        DIRECTORY.mkdir(exist_ok=True, parents=True)
        with file.open("x") as f:
            f.write(data)
    check(file.read_text() == data, "Reconstruction changed")
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE / (panel + ".npz"), first=first, last=last)
    print(panel, len(rows), sha(data.encode()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=SETS)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--offline", action="store_true")
    build(**vars(cli.parse_args()))
