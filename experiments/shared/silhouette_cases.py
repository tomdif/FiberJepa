"""Generate and audit the new body, mirror and camera tests with known solutions."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import outline_cases as original
from .combined_push import check_source, store
from .combined_push import read_cases as earlier
from .outline_camera import Camera, draw, matrix
from .transcript import DOCS, check, emit, sha
from .transfer import PUSH, pool, setup

HOME = DOCS / "silhouettes"
PAIRS = HOME / "tasks"
CACHE = Path("scratch/silhouettes/tasks")
PER = original.PER
SEED = 673104826
INDEX = 10


def location(name, j):
    return PAIRS / f"{name}_{original.GROUPS[j]}.jsonl"


def reflection(cmd):
    result = cmd.copy()
    result[..., 0] *= -1
    return result


def mirror(images):
    return np.ascontiguousarray(images[..., ::-1, :])


def confirm(env, shape, s, g, u, seed, hit, first, last):
    original.reset(env, shape, seed, s, g)
    check(np.array_equal(mirror(first), mirror(env.render())), "Reflected start")
    demo = reflection(u)
    earliest = 0
    for t, cmd in enumerate(demo, 1):
        obs, _, ok, stop, _ = env.step(reflection(cmd.astype(float)))
        check(not stop, "Truncation")
        if ok and not earliest:
            earliest = t
    check(hit == earliest and np.allclose(obs["state"], g, atol=1e-8, rtol=0), "Mirrored witness")
    check(np.array_equal(mirror(last), mirror(env.render())), "Reflected end")


def process(env, name, j):
    k = list(PER).index(name)
    rng = np.random.default_rng([SEED, k, j])
    kind = original.GROUPS[j]
    count = PER[name]
    rows, frames = [], []
    for trial in range(1, 1 + count * 5000):
        item = original.attempt(env, rng, kind, name)
        if item is None:
            continue
        s, g, u, seed, hit, contacts, first, last = item
        if name == "corner":
            confirm(env, name, s, g, u, seed, hit, first, last)
        spec = draw(k + INDEX, j, len(rows))
        project = Camera(spec)
        pair = (first, last)
        rows.append(
            dict(
                shape=name,
                kind=kind,
                trial=trial,
                seed=seed,
                initial=s.tolist(),
                goal=g.tolist(),
                path=u.tolist(),
                reached=hit,
                contact=contacts,
                camera=spec,
                frames=[sha(x.tobytes()) for x in pair],
                tilted=[sha(project(x).tobytes()) for x in pair],
                reflected=[sha(mirror(x).tobytes()) for x in pair] if name == "corner" else [],
            )
        )
        frames.append(np.stack(pair))
        if len(rows) == count:
            print(name, kind, count, "witnesses in", trial, "draws", flush=True)
            return rows, np.stack(frames)
    raise RuntimeError("Insufficient validated pushes")


def generate(name, groups, write):
    setup()
    PAIRS.mkdir(exist_ok=True, parents=True)
    with pool(PUSH, 1) as envs:
        for j in groups:
            rows, rgb = process(envs[0], name, j)
            path = location(name, j)
            emit(
                path,
                "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows),
                write,
            )
            store(path.stem, dict(rgb=rgb), CACHE)


def validate(r, shape, j, i, previous):
    s, g, u = (np.asarray(r[k]) for k in ("initial", "goal", "path"))
    check(r["shape"] == shape and r["kind"] == original.GROUPS[j], "Group")
    check(r["camera"] == draw(list(PER).index(shape) + INDEX, j, i), "Camera")
    matrix(r["camera"])
    check(previous < r["trial"] <= PER[shape] * 5000 and 0 < r["seed"] < 2**31, "Trial")
    check(s.shape == g.shape == (7,) and np.isfinite(s + g).all() and not s[-2:].any(), "Pose")
    check(original.accepted(shape, r["kind"], s, g), "Qualification")
    check(0 < r["contact"] <= original.HORIZON and 0 < r["reached"] <= original.HORIZON, "Witness")
    check(
        u.shape == (original.HORIZON, 2)
        and np.abs(u).max() <= 1
        and np.array_equal(u, u.astype(np.float32)),
        "Commands",
    )
    for name in ("frames", "tilted"):
        check(
            len(r[name]) == 2 and all(len(bytes.fromhex(q)) == 32 for q in r[name]), "Image hashes"
        )


@lru_cache
def read_cases(name):
    found = []
    for j in range(4):
        rows = [json.loads(x) for x in location(name, j).read_text().splitlines()]
        check(len(rows) == PER[name], "Incomplete draw")
        prev = 0
        for i, r in enumerate(rows):
            validate(r, name, j, i, prev)
            check(
                len(r["reflected"]) == 2 * (name == "corner")
                and all(len(bytes.fromhex(v)) == 32 for v in r["reflected"]),
                "Mirror",
            )
            prev = r["trial"]
        found.extend(rows)
    return found


def audit():
    seen = check_source()
    for r in earlier():
        seen.update(r["frames"])
    for name in PER:
        for r in original.read_cases(name):
            seen.update(r["frames"] + r["tilted"])
    for name in PER:
        rows = read_cases(name)
        for r in rows:
            for h in r["frames"] + r["tilted"] + r["reflected"]:
                check(h not in seen, "Repeated pixels")
                seen.add(h)
        print(
            name, len(rows), sum(rows[(j + 1) * PER[name] - 1]["trial"] for j in range(4)), "draws"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=(*PER, "audit"))
    p.add_argument("--groups", type=int, nargs="+", choices=range(4), default=range(4))
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.name == "audit":
        check(not a.write, "Audit only")
        audit()
    else:
        generate(**vars(a))
