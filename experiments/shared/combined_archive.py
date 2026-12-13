"""Select late Cube and Reacher episodes outside the listed pools without model scores."""

from __future__ import annotations

import argparse
import csv
import io

import numpy as np

from .combined_push import HOME
from .exposure import prior
from .families import KEYS, families
from .sampling import SOURCE, draws, frames
from .transcript import DOCS, check, emit, read, sha

SEEDS = {"reacher": 87239916, "cube": 60317508}
COUNT = 256
DIFFICULT = {"reacher": "extreme", "cube": "lift"}
FIELDS = ("index", "group", "episode", "start", "row", "family", "current", "goal")


def excluded(task):
    all_draws = draws()
    seen = {r["episode"] for k, items in all_draws.items() if SOURCE[k] == task for r in items}
    if task == "cube":
        seen.update(prior())
    return seen


def eligible(db):
    from . import strain
    from .partition import partition

    ep = db.episodes
    key = db.task
    state = np.column_stack([db._f[k][:][ep.offsets] for k in KEYS[key]])
    check(sha(state.tobytes()) == read(DOCS / "families.json")[key]["initial_sha256"], "Archive")
    family, counts = families(state)
    train, held = partition(key, ep)
    pool = strain.source(db)
    pool[sorted(excluded(key))] = False
    if key == "reacher":
        development, _ = strain.panels(db)
        pool[ep.ep[development]] = False
    pool &= counts[family] == 1
    check(not pool[np.r_[train, held]].any() and not pool[ep.ban].any(), "Source reuse")
    return pool, family


def choose(db):
    from . import strain

    ep = db.episodes
    pool, family = eligible(db)
    n = int(pool.sum())
    rng = np.random.default_rng(SEEDS[db.task])
    usual = rng.permutation(np.flatnonzero(pool))[:COUNT]
    first = ep.offsets[usual] + rng.integers(0, ep.lengths[usual] - 25)
    pool[usual] = False
    ok = pool[ep.ep[:-25]] & (ep.left[:-25] >= 25)
    if db.task == "cube":
        height = db._f["privileged_block_0_pos"][:, 2]
        ok &= (height[:-25] <= 0.025) & (height[25:] >= 0.10)
    else:
        ok &= np.abs(db._f["qpos"][25:, 1]) > strain.LIMIT
    possible = np.flatnonzero(ok)
    unique, offset, count = np.unique(ep.ep[possible], return_index=True, return_counts=True)
    print(db.task, n, "eligible,", len(unique), "difficult after ordinary sample", flush=True)
    check(len(unique) >= COUNT and len(usual) == COUNT, "Insufficient episodes")
    selected = rng.permutation(len(unique))[:COUNT]
    difficult = possible[offset[selected] + rng.integers(0, count[selected])]
    rows = np.r_[first, difficult]
    check(np.array_equal(ep.ep[rows], ep.ep[rows + 25]), "Episode boundary")
    check(len(set(family[ep.ep[rows]].tolist())) == 2 * COUNT, "Initial overlap")
    return rows, family


def location(task):
    return HOME / f"{task}.csv"


def validate(task, text):
    stream = csv.DictReader(io.StringIO(text))
    check(tuple(stream.fieldnames) == FIELDS, "Columns")
    records = []
    seen = excluded(task)
    for i, r in enumerate(stream):
        for k in ("index", "episode", "row", "start", "family"):
            r[k] = int(r[k])
        check(
            r["index"] == i and r["group"] == ("random" if i < COUNT else DIFFICULT[task]), "Order"
        )
        check(
            r["episode"] not in seen
            and min(r["episode"], r["family"], r["start"]) >= 0
            and r["start"] + 25 < 201
            and r["row"] == 201 * r["episode"] + r["start"],
            "Source",
        )
        check(all(len(r[k]) == 64 for k in ("current", "goal")), "Hash length")
        records.append(r)
    check(
        len(records) == 2 * COUNT
        and all(len({r[k] for r in records}) == len(records) for k in ("row", "episode", "family")),
        "Count or duplicates",
    )
    return records


def read_cases(task):
    return validate(task, location(task).read_text())


def generate(db, write):
    task = db.task
    ep = db.episodes
    rows, family = choose(db)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for i, (r, x, y) in enumerate(zip(rows, frames(db, rows), frames(db, rows + 25), strict=True)):
        group = "random" if i < COUNT else DIFFICULT[task]
        j = ep.ep[r]
        writer.writerow([i, group, j, ep.st[r], r, family[j], x, y])
    text = out.getvalue()
    validate(task, text)
    emit(location(task), text, write)


def run(tasks, write, offline, count_only):
    check(not (write and (offline or count_only)), "Invalid write")
    HOME.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        if offline:
            print(task, len(read_cases(task)), sha(location(task).read_bytes()))
        else:
            from fiber.data import Archive

            with Archive(task) as db:
                if count_only:
                    choose(db)
                else:
                    generate(db, write)
                    print(task, len(read_cases(task)), sha(location(task).read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", choices=tuple(SEEDS), nargs="+", default=list(SEEDS))
    p.add_argument("--write", action="store_true")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--count-only", action="store_true")
    run(**vars(p.parse_args()))
