"""Fix initial and goal images before evaluating any model on the new panels.

The evaluator uses episode state for sampling, reset and grading only. The
policy sees RGB and its own past controls through fiber.evaluate. No rollout
or learned model is needed for this script.
"""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

import numpy as np

from .arrangements import GROUPS, read_cases
from .families import KEYS, families
from .transcript import DOCS, TASKS, check, emit, read, sha

DIR = DOCS / "confirmation"
DRAWS = DIR / "draws.csv"
PREFIX = 319084675
LIFT = 85470327
EVALUATION = 85596891
SOURCE = {
    **{"reserve_" + t: t for t in TASKS},
    "later": "pusht",
    "elbow": "reacher",
    "lifting": "cube",
    "generated": "pusht",
}
SIZES = {
    **{"reserve_" + t: 64 for t in TASKS},
    "later": 2048,
    "elbow": 1024,
    "lifting": 1024,
    "generated": 1024,
}
KEYS_CSV = (
    "panel",
    "task",
    "index",
    "group",
    "row",
    "episode",
    "start",
    "family",
    "seen",
    "env_seed",
    "current",
    "goal",
)


def cube(ep, eligible, height, n=512):
    """Uniform episodes first, then a uniform legal window in each episode."""
    rng = np.random.default_rng(LIFT)
    ids = rng.permutation(np.flatnonzero(eligible))[:n]
    ordinary = ep.offsets[ids] + rng.integers(0, ep.lengths[ids] - 25)
    other = eligible.copy()
    other[ids] = False
    ok = (
        other[ep.ep[:-25]] & (ep.left[:-25] >= 25) & (height[:-25] <= 0.025) & (height[25:] >= 0.10)
    )
    possible = np.flatnonzero(ok)
    unique, first, count = np.unique(ep.ep[possible], return_index=True, return_counts=True)
    check(len(unique) >= n and len(ids) == n, "Too few lift windows")
    choice = rng.permutation(len(unique))[:n]
    selected = possible[first[choice] + rng.integers(0, count[choice])]
    return np.r_[ordinary, selected]


def selection(db, training, held, group):
    from . import offprefix, strain
    from .develop import starts

    ep = db.episodes
    rng = np.random.default_rng(PREFIX + TASKS.index(db.task))
    src = ep.offsets[held] + rng.integers(0, ep.lengths[held] - 25)
    out = {"reserve_" + db.task: (src, ("reserve",))}
    dev = ep.ep[starts(db)]
    if db.task == "pusht":
        old, new, _ = offprefix.panels(db)
        dev = np.r_[dev, ep.ep[old]]
        out["later"] = (new, ("later",))
    elif db.task == "reacher":
        old, new = strain.panels(db)
        dev = np.r_[dev, ep.ep[old]]
        out["elbow"] = (new, ("random", "extreme"))
    elif db.task == "cube":
        h = db._f["privileged_block_0_pos"][:, 2]
        out["lifting"] = (cube(ep, strain.source(db), h), ("random", "lift"))
    all_rows = np.concatenate([r for r, _ in out.values()])
    ids = ep.ep[all_rows]
    check(np.array_equal(ids, ep.ep[all_rows + 25]) and len(np.unique(ids)) == len(ids), "Episodes")
    check(not np.isin(ids, np.r_[training, dev]).any() and not ep.ban[ids].any(), "Source leak")
    seen = np.where(
        np.isin(group, group[training]),
        "training",
        np.where(np.isin(group, group[dev]), "development", "neither"),
    )
    return out, seen


def frames(db, rows):
    # Use the same decompression path and bit representation as the evaluation.
    for i in range(0, len(rows), 64):
        for v in db.frames(rows[i : i + 64]):
            check(v.shape == (224, 224, 3) and v.dtype == np.uint8, "Expected 224 RGB")
            yield sha(np.ascontiguousarray(v).tobytes())


def export():
    from fiber.data import Archive

    from .partition import partition

    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(KEYS_CSV)
    for task in TASKS:
        with Archive(task) as db:
            ep = db.episodes
            train, held = partition(task, ep)
            state = np.column_stack([db._f[k][:][ep.offsets] for k in KEYS[task]])
            audit = read(DOCS / "families.json")
            check(sha(state.tobytes()) == audit[task]["initial_sha256"], "Episode initials")
            group, _ = families(state)
            panels, seen = selection(db, train, held, group)
            for panel, (rows, groups) in panels.items():
                print("Reading", panel, len(rows), "pairs", flush=True)
                first = list(frames(db, rows))
                goal = list(frames(db, rows + 25))
                for i, r in enumerate(rows):
                    j = ep.ep[r]
                    out.writerow(
                        [
                            panel,
                            task,
                            i,
                            groups[i * len(groups) // len(rows)],
                            r,
                            j,
                            ep.st[r],
                            group[j],
                            seen[j],
                            EVALUATION + i,
                            first[i],
                            goal[i],
                        ]
                    )
    for i, r in enumerate(read_cases("new")):
        out.writerow(
            [
                "generated",
                "pusht",
                i,
                r["kind"],
                26 * i,
                i,
                0,
                i,
                "constructed",
                r["seed"],
                *r["frames"],
            ]
        )
    return stream.getvalue()


def parse(text):
    reader = csv.DictReader(io.StringIO(text))
    check(tuple(reader.fieldnames) == KEYS_CSV, "Panel schema")
    data = {p: [] for p in SOURCE}
    episodes = set()
    for r in reader:
        for k in ("index", "row", "episode", "start", "family", "env_seed"):
            r[k] = int(r[k])
        p = r["panel"]
        check(r["task"] == SOURCE[p] and r["index"] == len(data[p]), "Draw order")
        check(all(len(bytes.fromhex(r[k])) == 32 for k in ("current", "goal")), "RGB digest")
        if p != "generated":
            key = (r["task"], r["episode"])
            check(
                key not in episodes and r["env_seed"] == EVALUATION + r["index"],
                "Duplicate source or seed",
            )
            episodes.add(key)
            check(r["seen"] in ("training", "development", "neither"), "Family membership")
        data[p].append(r)
    check({k: len(v) for k, v in data.items()} == SIZES, "Size")
    later = data["later"]
    check(sum(r["seen"] == "training" for r in later) == 12, "Training resets")
    fresh = [r for r in later if r["seen"] == "neither"]
    check(len(fresh) == 320 and len({r["family"] for r in fresh}) == 23, "New resets")
    check(all(r["seen"] == "training" for r in data["reserve_pusht"]), "Expected shared resets")
    for p, labels in (
        ("elbow", ("random", "extreme")),
        ("lifting", ("random", "lift")),
        ("generated", GROUPS),
    ):
        check(
            [r["group"] for r in data[p]] == list(np.repeat(labels, 1024 // len(labels))),
            "Stratum order",
        )
    for a, b in zip(data["generated"], read_cases("new"), strict=True):
        i = a["index"]
        check(
            [a["current"], a["goal"]] == b["frames"]
            and a["env_seed"] == b["seed"]
            and a["row"] == 26 * i
            and a["episode"] == a["family"] == i
            and a["start"] == 0,
            "Generated image pair",
        )
    return data


def draws(path: Path = DRAWS):
    return parse(path.read_text())


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--write", action="store_true")
    c.add_argument("--offline", action="store_true")
    args = c.parse_args()
    if not args.offline:
        measurements = export()
        parse(measurements)
        emit(DRAWS, measurements, args.write)
    for panel, records in draws().items():
        print(
            panel,
            len(records),
            len(set(r["family"] for r in records)),
            dict(Counter(a["seen"] for a in records)),
        )
