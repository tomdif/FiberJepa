"""Generate physically verified 25-move pushes with periodic changes in direction."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .arrangements import gap, unit
from .combined_push import check_source, store
from .combined_push import read_cases as earlier
from .outline_camera import Camera, draw, matrix
from .transcript import DOCS, check, emit, sha
from .turn_return import GROUPS

SHAPES = {"standard": ("T", 2), "short": ("small_tee", 6), "corner": ("L", 1)}
PILOT = 381542045
HORIZON = 25
PER = {"standard": 256, "short": 128, "corner": 128}
SEED = 17439916
HOME = DOCS / "outlines"
CACHE = Path("scratch/outlines")


def accepted(shape, kind, s, g):
    finger, shift, turn = gap(s, g)
    if not (
        25 <= g[:2].min() and g[:2].max() <= 487 and 114 <= g[2:4].min() and g[2:4].max() <= 398
    ):
        return False
    minimum = 120 if shape == "standard" else 90
    effect = (shift >= 100 and turn <= 60) if kind.startswith("translate") else turn >= minimum
    position = finger <= 15 if kind.endswith("return") else finger >= 140
    return bool(effect and position)


def reset(env, shape, seed, initial, goal):
    name, index = SHAPES[shape]
    env.reset(
        seed=int(seed),
        options=dict(
            state=initial.copy(),
            goal_state=initial.copy(),
            variation_values={
                "block.shape": index,
                "block.scale": 40.0 if shape == "standard" else 24.0,
            },
        ),
    )
    check(env.shapes[env.variation_space["block"]["shape"].value] == name, "Outline")
    check(np.allclose(env._get_obs(), initial, rtol=0, atol=1e-8), "Unstable initial state")
    env._set_goal_state(goal.copy())


def path(rng, kind):
    p = rng.uniform(191, 321, 2)
    theta, phi = rng.uniform(0, 2 * np.pi, 2)
    e = unit(phi)
    f = unit(phi + np.pi / 2)
    r = rng.uniform(148, 179)
    u = p + r * e
    if kind.endswith("return"):
        v = u + rng.uniform(-9, 9, 2)
    else:
        v = p + rng.uniform(105, 173) * unit(phi + rng.uniform(1.15, 5.13))
    # Map a nonuniform clock through one smooth loop and a smaller second harmonic.
    t = np.arange(HORIZON + 1) / HORIZON
    phase = rng.uniform(0, 2 * np.pi)
    q = (2 * np.pi * t + rng.uniform(0, 0.42) * (np.sin(2 * np.pi * t + phase) - np.sin(phase)))[
        :, None
    ]
    tangent = np.sin(q) * rng.uniform(-130, 130)
    depth = (1 - np.cos(q)) * 0.5
    center = p + e * rng.uniform(-140, 40) + f * rng.uniform(-76, 76)
    curl = np.sin(2 * q) * rng.uniform(-26, 26) * unit(rng.uniform(0, 2 * np.pi))
    points = u + (q / (2 * np.pi)) * (v - u) + depth * (center - (u + v) / 2) + tangent * f + curl
    if points.min() < 24 or points.max() > 488:
        return
    actions = (np.diff(points, axis=0) / 40.7).astype(np.float32)
    if np.abs(actions).max() > 1.0:
        return
    return np.r_[u, p, theta, 0.0, 0.0], actions


def attempt(env, rng, kind, shape):
    req = path(rng, kind)
    if req is None:
        return
    initial, actions = req
    seed = int(rng.integers(1, 2**31))
    reset(env, shape, seed, initial, initial)
    if env.n_contact_points:
        return
    contacts = 0
    for a in actions:
        obs, _, _, truncated, info = env.step(a.astype(float))
        check(not truncated, "Truncated")
        contacts += int(info["n_contacts"] > 0)
    goal = obs["state"].copy()
    if not contacts or not accepted(shape, kind, initial, goal):
        return
    reset(env, shape, seed, initial, goal)
    first = env.render().copy()
    hit = 0
    for t, a in enumerate(actions, 1):
        obs, _, done, truncated, _ = env.step(a.astype(float))
        check(not truncated, "Truncated")
        if done and not hit:
            hit = t
    check(hit and done and np.allclose(obs["state"], goal, rtol=0, atol=1e-8), "Goal")
    last = env.render().copy()
    return initial, goal, actions, seed, hit, contacts, first, last


def location(shape, j):
    return HOME / f"{shape}_{GROUPS[j]}.jsonl"


def process(env, shape, j, pilot):
    k = list(SHAPES).index(shape)
    rng = np.random.default_rng([PILOT if pilot else SEED, k, j])
    kind = GROUPS[j]
    count = 8 if pilot else PER[shape]
    records, images = [], []
    begin = time.monotonic()
    for trial in range(1, 1 + count * 5000):
        item = attempt(env, rng, kind, shape)
        if item is None:
            continue
        initial, goal, moves, seed, hit, contacts, first, last = item
        spec = draw(k, j, len(records), pilot=pilot)
        project = Camera(spec)
        photos = (first, last)
        records.append(
            dict(
                shape=shape,
                kind=kind,
                trial=trial,
                seed=seed,
                initial=initial.tolist(),
                goal=goal.tolist(),
                path=moves.tolist(),
                reached=hit,
                contact=contacts,
                camera=spec,
                frames=[sha(p.tobytes()) for p in photos],
                tilted=[sha(project(p).tobytes()) for p in photos],
            )
        )
        images.append(np.stack(photos))
        if len(records) == count:
            print(shape, kind, count, "in", trial, round(time.monotonic() - begin, 2), flush=True)
            return records, np.stack(images)
    raise RuntimeError(f"Found only {len(records)} witnesses for {shape} {kind}")


def generate(shape, groups, pilot, write):
    from .transfer import PUSH, pool, setup

    setup()
    HOME.mkdir(parents=True, exist_ok=True)
    with pool(PUSH, 1) as envs:
        for j in groups:
            records, images = process(envs[0], shape, j, pilot)
            file = location(shape, j)
            if not pilot:
                emit(
                    file,
                    "".join(
                        json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                        for r in records
                    ),
                    write,
                )
            store(("pilot_" if pilot else "") + file.stem, {"rgb": images}, CACHE)


def validate(r, shape, j, i, previous):
    s, g, u = (np.asarray(r[k]) for k in ("initial", "goal", "path"))
    check(r["shape"] == shape and r["kind"] == GROUPS[j], "Group")
    check(r["camera"] == draw(list(SHAPES).index(shape), j, i), "Camera")
    matrix(r["camera"])
    check(previous < r["trial"] <= PER[shape] * 5000 and 0 < r["seed"] < 2**31, "Trial")
    check(s.shape == g.shape == (7,) and np.isfinite(s + g).all() and not s[-2:].any(), "Pose")
    check(accepted(shape, r["kind"], s, g), "Qualification")
    check(0 < r["contact"] <= HORIZON and 0 < r["reached"] <= HORIZON, "Witness")
    check(
        u.shape == (HORIZON, 2)
        and np.abs(u).max() <= 1
        and np.array_equal(u, u.astype(np.float32)),
        "Commands",
    )
    for name in ("frames", "tilted"):
        check(
            len(r[name]) == 2 and all(len(bytes.fromhex(q)) == 32 for q in r[name]), "Image hashes"
        )


def read_cases(shape):
    found = []
    for j in range(len(GROUPS)):
        rows = [json.loads(v) for v in location(shape, j).read_text().splitlines()]
        check(len(rows) == PER[shape], "Count")
        t = 0
        for i, r in enumerate(rows):
            validate(r, shape, j, i, t)
            t = r["trial"]
        found.extend(rows)
    return found


def audit():
    seen = check_source()
    for r in earlier():
        seen.update(r["frames"])
    for shape in SHAPES:
        rows = read_cases(shape)
        for r in rows:
            for h in r["frames"] + r["tilted"]:
                check(h not in seen, "Repeated frame")
                seen.add(h)
        print(
            shape,
            len(rows),
            sum(rows[(j + 1) * PER[shape] - 1]["trial"] for j in range(4)),
            "draws",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", choices=(*SHAPES, "audit"))
    p.add_argument("--groups", type=int, nargs="+", choices=range(4), default=list(range(4)))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.shape == "audit":
        check(not args.pilot and not args.write, "No simulation during audit")
        audit()
    else:
        check(not (args.pilot and args.write), "Pilot cannot write held cases")
        generate(**vars(args))
