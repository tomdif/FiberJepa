"""Prepare synchronized observations from scenes outside the earlier DROID panels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import audit, droid_data, droid_more, streams
from .download import digest
from .robot_data import ensure, store, valid_rows

ROOT = Path("scratch/droid_scenes")
INDEX = audit.PAPER / "droid_scenes.json"
STOP = 6144
SEED = 385419
SUPPORT = 192
PARTS = ("dev", "test")


def collect(root):
    droid_data.groups(root)
    paths = [
        root / r.split()[0] for r in (root / droid_data.CSV).read_text().splitlines() if r.strip()
    ]
    rank = np.random.default_rng(932835).permutation(len(paths))
    used = set()
    seen = set()
    groups = {}
    missing = 0
    duplicate = 0
    for position, episode in enumerate(rank):
        file = paths[episode]
        try:
            uid, key = droid_more.metadata(file)
        except ValueError:
            missing += 1
            continue
        if position < STOP:
            seen.add(key)
            used.add(uid)
            continue
        if uid in used:
            duplicate += 1
            continue
        used.add(uid)
        if key not in seen:
            groups.setdefault(key, []).append(int(episode))
    print(
        "Known scenes and remaining pools", len(seen), len(groups), missing, duplicate, flush=True
    )
    samples = list(groups.values())
    order = np.random.default_rng(SEED).permutation(len(samples))
    return dict(
        seen=len(seen), missing=missing, duplicates=duplicate, groups=[samples[i] for i in order]
    ), paths


def extract(candidates):
    """Take the first two complete clips, without consulting their prediction quality."""
    accepted = []
    skipped = []
    for entry in candidates:
        result = droid_data.extract(entry)
        if isinstance(result, str):
            skipped.append([entry[0], result])
        else:
            start, clip = result
            accepted.append((entry[0], start, clip))
            if len(accepted) == 2:
                break
    return accepted, skipped


def pack(folder, part, entries):
    begins = []
    scenes = []
    values = {}
    for scene, accepted in entries:
        for i, first, data in accepted[: 1 if part == "dev" else 2]:
            begins.append([i, first])
            scenes.append(scene)
            for k, v in data.items():
                values.setdefault(k, []).append(v)
    arrays = {k: np.concatenate(v) for k, v in values.items()}
    file = folder / (part + ".npz")
    store(file, **arrays)
    print(part, len(entries), len(begins), flush=True)
    return dict(
        starts=begins,
        scene=scenes,
        frames=len(arrays["episode"]),
        windows=len(valid_rows(arrays["episode"], arrays["step"])),
        sha256=digest(file),
    )


def build(source, output, workers):
    candidates, paths = collect(source)
    record = dict(
        **candidates,
        archive=droid_data.SHA256,
        extractor=digest(Path(droid_data.__file__)),
        builder=digest(Path(__file__)),
        seed=SEED,
        excluded={},
        complete=[],
    )
    jobs = [[(n, paths[n]) for n in group] for group in record["groups"]]
    parts = {k: [] for k in PARTS}
    folder = output / "droid"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, (accepted, skips) in enumerate(pool.map(extract, jobs)):
            if skips:
                record["excluded"][str(number)] = skips
            record["complete"].append([[n, t] for n, t, _ in accepted])
            if not accepted:
                continue
            part = "dev" if len(parts["dev"]) < SUPPORT else "test"
            parts[part].append((number, accepted))
            if number % 100 == 0:
                print("scene", number, flush=True)
    for part in PARTS:
        record[part] = pack(folder, part, parts[part])
    check(record)
    path = folder / "index.json"
    if not path.exists():
        path.write_text(json.dumps(record, indent=2) + "\n")
    ensure(record == audit.record(path), "Different scene inputs")


def check(record):
    ensure(
        record["archive"] == droid_data.SHA256
        and record["builder"] == digest(Path(__file__))
        and record["extractor"] == digest(Path(droid_data.__file__))
        and record["seed"] == SEED,
        "Different preparation",
    )
    rank = np.random.default_rng(932835).permutation(74896)
    lookup = {int(k): i for i, k in enumerate(rank)}
    groups = record["groups"]
    flat = [i for group in groups for i in group]
    ensure(
        len(set(flat)) == len(flat) and min(lookup[k] for k in flat) >= STOP,
        "Overlapping scene candidate",
    )
    order = np.random.default_rng(SEED).permutation(len(groups))
    first = [lookup[groups[i][0]] for i in np.argsort(order)]
    ensure(first == sorted(first), "Scene order")
    rows = {k: [] for k in PARTS}
    stats = Counter()
    for n, (g, a) in enumerate(zip(groups, record["complete"], strict=True)):
        attempted = [i for i, _ in a] + [i for i, _ in record["excluded"].get(str(n), [])]
        ensure(
            g == sorted(g, key=lookup.get)
            and len(a) <= 2
            and (len(a) == 2 or len(attempted) == len(g))
            and sorted(attempted, key=lookup.get) == g[: len(attempted)]
            and [i for i, _ in a] == sorted((i for i, _ in a), key=lookup.get),
            "Wrong sample",
        )
        if not a:
            continue
        part = "dev" if stats["dev"] < SUPPORT else "test"
        stats[part] += 1
        rows[part].extend((n, r) for r in a[: 1 if part == "dev" else 2])
    ensure(stats["dev"] == SUPPORT and stats["test"] > 100, "Too few scenes")
    for part in PARTS:
        actual = record[part]
        ensure(
            list(zip(actual["scene"], actual["starts"], strict=True)) == rows[part]
            and actual["frames"] == 48 * len(rows[part])
            and actual["windows"] == 38 * len(rows[part]),
            "Different panel",
        )


def load(part, stats, device, root=ROOT):
    ensure(part in PARTS, "No training use")
    fixed = audit.record(INDEX)
    check(fixed)
    ensure(fixed == audit.record(root / "droid" / "index.json"), "Incorrect scene index")
    ds = streams.load("droid", part, root=root, stats=stats, device=device, verify=False)
    ensure(ds.sha256 == fixed[part]["sha256"], "Incorrect scene pack")
    return ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/hjepa/droid"))
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    a = p.parse_args()
    build(a.root, a.output, a.workers)
