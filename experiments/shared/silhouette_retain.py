"""Reserve additional physical tasks outside both earlier validation grids."""

from __future__ import annotations

import argparse
import csv
import io
import json

import numpy as np

from . import combined_archive as original
from . import combined_rooms as routes
from . import outline_retain as previous_draw
from .combined_push import store
from .silhouette_cases import CACHE
from .silhouette_cases import PAIRS as HOME
from .transcript import check, emit, sha

SEEDS = {"tworoom": 541507960, "fourroom": 623170974, "reacher": 863512269, "cube": 543106674}
ROOMS = tuple(routes.SEEDS)
ARCHIVE = tuple(original.SEEDS)


def location(task):
    return HOME / (task + (".csv" if task in ARCHIVE else ".jsonl"))


def validate(task, text):
    if task in ARCHIVE:
        rows = original.validate(task, text)
        previous = original.read_cases(task) + previous_draw.read_cases(task)
        for key in ("row", "family", "episode"):
            check({r[key] for r in rows}.isdisjoint(r[key] for r in previous), "Source reuse")
        return rows
    check(task in ROOMS, "Unsupported source")
    seen = {tuple(r["frames"]) for r in routes.read_cases(task) + previous_draw.read_cases(task)}
    rows = [json.loads(s) for s in text.splitlines()]
    check(len(rows) == len(routes.GROUPS[task]) * routes.PER, "Room count")
    for j in range(4):
        rng = np.random.default_rng([SEEDS[task], j])
        for i in range(routes.PER):
            r = rows[j * routes.PER + i]
            ref = routes.route(task, rng, j, i % 2)
            check(all(r[k] == v for k, v in ref.items()), "Route differs")
            check(0 < r["reached"] <= len(r["path"]) <= routes.BUDGET[task], "Witness")
            check(np.abs(r["path"]).max() <= 1, "Commands")
            key = tuple(r["frames"])
            check(
                len(key) == 2
                and key[0] != key[1]
                and key not in seen
                and all(len(bytes.fromhex(v)) == 32 for v in key),
                "Repeated route",
            )
            seen.add(key)
    return rows


def read_cases(task):
    return validate(task, location(task).read_text())


def sample(db):
    from . import strain

    ep = db.episodes
    task = db.task
    pool, family = original.eligible(db)
    old = original.read_cases(task) + previous_draw.read_cases(task)
    pool[[r["episode"] for r in old]] = False
    count = original.COUNT
    rng = np.random.default_rng(SEEDS[task])
    ok = pool[ep.ep[:-25]] & (ep.left[:-25] >= 25)
    if task == "cube":
        z = db._f["privileged_block_0_pos"][:, 2]
        ok &= (z[:-25] <= 0.025) & (z[25:] >= 0.10)
    else:
        ok &= np.abs(db._f["qpos"][25:, 1]) > strain.LIMIT
    candidates = np.flatnonzero(ok)
    episodes, start, size = np.unique(ep.ep[candidates], return_index=True, return_counts=True)
    print(task, len(episodes), "difficult episodes from", int(pool.sum()), "eligible")
    check(len(episodes) >= count and int(pool.sum()) >= 2 * count, "Insufficient episodes")
    chosen = rng.permutation(len(episodes))[:count]
    hard = candidates[start[chosen] + rng.integers(0, size[chosen])]
    pool[episodes[chosen]] = False
    ordinary = rng.permutation(np.flatnonzero(pool))[:count]
    first = ep.offsets[ordinary] + rng.integers(0, ep.lengths[ordinary] - 25)
    rows = np.r_[first, hard]
    check(np.array_equal(ep.ep[rows], ep.ep[rows + 25]), "Crossed episode")
    return rows, family


def archive(task):
    from fiber.data import Archive

    from .sampling import frames

    with Archive(task) as db:
        rows, family = sample(db)
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(original.FIELDS)
        for i, (r, x, y) in enumerate(
            zip(rows, frames(db, rows), frames(db, rows + 25), strict=True)
        ):
            kind = "random" if i < original.COUNT else original.DIFFICULT[task]
            j = db.episodes.ep[r]
            writer.writerow([i, kind, j, db.episodes.st[r], r, family[j], x, y])
        return stream.getvalue()


def rooms(task):
    from fiber.evaluate import close_env, make_env

    from .transfer import setup

    if task == "fourroom":
        from fiber.hbench import make as make_env

    setup()
    env = make_env(task)
    rows, images = [], []
    try:
        for j, kind in enumerate(routes.GROUPS[task]):
            rng = np.random.default_rng([SEEDS[task], j])
            for i in range(routes.PER):
                r = routes.route(task, rng, j, i % 2)
                first, pair = routes.witness(env, task, r)
                again, repeat = routes.witness(env, task, r)
                check(first == again and np.array_equal(pair, repeat), "Unstable witness")
                rows.append(dict(r, reached=first, frames=[sha(p.tobytes()) for p in pair]))
                images.append(pair)
            print(task, kind, routes.PER, "repeated solutions", flush=True)
    finally:
        close_env(env)
    store(task, {"rgb": np.stack(images)}, CACHE)
    return "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)


def main(tasks, write, offline):
    check(not (offline and write), "Cannot write in offline mode")
    HOME.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        if not offline:
            text = archive(task) if task in ARCHIVE else rooms(task)
            validate(task, text)
            emit(location(task), text, write)
        print(task, len(read_cases(task)), sha(location(task).read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=tuple(SEEDS), default=list(SEEDS))
    p.add_argument("--write", action="store_true")
    p.add_argument("--offline", action="store_true")
    main(**vars(p.parse_args()))
