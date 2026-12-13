"""Short contact tests constructed with random waypoint paths and physical witnesses.

This file contains no policy calls. The direct paths used to create the
targets are not passed to the controller, used for fitting or added to search.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .arrangements import reset, unit, witness
from .transcript import DOCS, check, emit, sha
from .turn_return import GROUPS, accept

HOME = DOCS / "combined"
CACHE = Path("scratch/combined")
LENGTH = 25
COUNT = 512
SEED = 65214669
PILOT = 88150012


def propose(rng, kind):
    # Three random waypoints give four straight pushes of different lengths.
    center = rng.uniform(176, 336, size=2)
    theta, phi = rng.uniform(0, 2 * np.pi, 2)
    start = center + rng.uniform(150, 182) * unit(phi)
    points = center + rng.uniform(-115, 115, (3, 2))
    last = (
        start
        if kind.endswith("return")
        else center + rng.uniform(75, 181) * unit(rng.uniform(0, 2 * np.pi))
    )
    path = np.vstack((start, points, last))
    if path.min() < 24 or path.max() > 488:
        return
    segments = np.diff(path, axis=0)
    extent = np.abs(segments).max(1)
    ticks = np.maximum(np.ceil(extent / 40.7).astype(int), 2)
    if ticks.sum() > LENGTH:
        return
    while ticks.sum() < LENGTH:
        ticks[(extent / ticks).argmax()] += 1
    actions = np.repeat(segments / (40.7 * ticks[:, None]), ticks, axis=0).astype(np.float32)
    check(actions.shape == (LENGTH, 2) and np.abs(actions).max() <= 1, "Bounded witness")
    return np.r_[start, center, theta, 0.0, 0.0], actions


def take(env, rng, kind):
    proposal = propose(rng, kind)
    if proposal is None:
        return
    state, u = proposal
    seed = int(rng.integers(1, 2**31))
    reset(env, seed, state, state)
    if env.n_contact_points:
        return
    contacts = 0
    for act in u:
        obs, _, _, truncated, info = env.step(act.astype(np.float64))
        check(not truncated, "Short simulation")
        contacts += int(info["n_contacts"] > 0)
    goal = obs["state"].copy()
    if not contacts or not accept(kind, state, goal):
        return
    first, last, hit = witness(env, seed, state, u, goal)
    return (
        dict(
            kind=kind,
            seed=seed,
            initial=state.tolist(),
            goal=goal.tolist(),
            path=u.tolist(),
            reached=hit,
            contact=contacts,
            frames=[sha(v.tobytes()) for v in (first, last)],
        ),
        np.stack((first, last)),
    )


def generate(env, j, seed, n):
    rng = np.random.default_rng([seed, j])
    found = []
    for attempt in range(1, n * 4000 + 1):
        row = take(env, rng, GROUPS[j])
        if row is not None:
            found.append(row)
            if len(found) == n:
                print(GROUPS[j], n, "from", attempt, flush=True)
                return found
    raise RuntimeError(f"{GROUPS[j]} produced {len(found)} witnesses")


def location(j):
    return HOME / f"push_{GROUPS[j]}.jsonl"


def store(label, data, folder=CACHE):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{label}.npz"
    if not file.exists():
        with file.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(file, allow_pickle=False) as f:
        check(
            set(f.files) == set(data) and all(np.array_equal(f[k], v) for k, v in data.items()),
            "Cache changed",
        )


def check_source():
    paths = [DOCS / "arrangements" / f"{p}.jsonl" for p in ("practice", "new")]
    paths += [DOCS / "turn_return" / f"{p}.jsonl" for p in ("practice", "independent")]
    paths.append(DOCS / "response" / "fresh.jsonl")
    seen = set()
    for source in paths:
        for line in source.read_text().splitlines():
            seen.update(json.loads(line)["frames"])
    return seen


def read_cases():
    seen = check_source()
    rows = []
    for j, kind in enumerate(GROUPS):
        group = [json.loads(x) for x in location(j).read_text().splitlines()]
        check(len(group) == COUNT, "Push count")
        for r in group:
            s, g, u = (np.asarray(r[k]) for k in ("initial", "goal", "path"))
            check(
                s.shape == g.shape == (7,) and np.isfinite(s + g).all() and not s[-2:].any(), "Pose"
            )
            check(r["kind"] == kind and accept(kind, s, g), "Qualification")
            check(0 < r["reached"] <= LENGTH and 0 < r["contact"] <= LENGTH, "Witness")
            check(
                u.shape == (LENGTH, 2)
                and np.abs(u).max() <= 1
                and np.array_equal(u, u.astype(np.float32)),
                "Path",
            )
            for key in r["frames"]:
                check(len(key) == 64 and key not in seen, "Repeated push frame")
                seen.add(key)
        rows.extend(group)
    return rows


def main(groups, pilot, write, offline):
    if offline:
        check(not pilot and not write, "Need simulation")
        print("Pushes", len(read_cases()))
        return
    from fiber.evaluate import close_env, make_env

    from .transfer import setup

    setup()
    env = make_env("pusht")
    HOME.mkdir(exist_ok=True, parents=True)
    try:
        for j in groups:
            entries = generate(env, j, PILOT if pilot else SEED, 8 if pilot else COUNT)
            if not pilot:
                rows, frames = zip(*entries, strict=True)
                text = "".join(
                    json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
                )
                emit(location(j), text, write)
                store(location(j).stem, {"rgb": np.stack(frames)})
    finally:
        close_env(env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groups", nargs="+", type=int, choices=range(4), default=range(4))
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--offline", action="store_true")
    main(**vars(cli.parse_args()))
