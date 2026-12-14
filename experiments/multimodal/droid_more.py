"""Fresh camera and motion observations for a follow-up on sensor agreement.

Retain the original exclusion, frame selection and preprocessing. The new
panels use the remainder of the two held-out pools. Export numeric indices
only. Keep identifying metadata and sensor arrays local.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import audit, droid_data, streams
from .download import digest
from .robot_data import ensure, store, valid_rows

ROOT = Path("scratch/droid_more")
REFERENCE = streams.DATA / "droid" / "index.json"
INDEX = audit.PAPER / "droid_more.json"
PARTS = ("dev", "test")


def candidates(root):
    earlier = droid_data.groups(root)
    paths = [r.split()[0] for r in (root / droid_data.CSV).read_text().splitlines() if r.strip()]
    rank = np.random.default_rng(932835).permutation(len(paths))
    old = {int(i) for part in earlier.values() for i, _ in part}
    new = {}
    for k, start in (("dev", 0), ("test", 1536)):
        previous = [int(i) for i, _ in earlier[k]]
        ensure(rank[start : start + 384].tolist() == previous, "Original split changed")
        ids = rank[start + 384 : start + 1536].tolist()
        ensure(len(ids) == len(set(ids)) == 1152 and not old.intersection(ids), "Overlapping pool")
        old.update(ids)
        new[k] = [(i, root / paths[i]) for i in ids]
    return earlier, new


def metadata(path):
    for f in sorted(path.glob("*.json")):
        m = audit.record(f)
        if "left_mp4_path" in m:
            return m["uuid"], (m["lab"], m["scene_id"])
    raise ValueError("Missing metadata")


def build(root, output, workers):
    old, new = candidates(root)
    prior = audit.record(REFERENCE)
    used = set()
    scenes = {}
    training = set()
    for k in ("train", *PARTS):
        lookup = dict(old[k])
        for i, _ in prior[k]["starts"]:
            uid, scene = metadata(lookup[i])
            ensure(uid not in used, "Duplicate record")
            used.add(uid)
            number = scenes.setdefault(scene, len(scenes))
            if k == "train":
                training.add(number)
    report = dict(
        index=droid_data.SHA256,
        earlier=digest(REFERENCE),
        extractor=digest(Path(droid_data.__file__)),
    )
    out = output / "droid"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part, items in new.items():
            start, scene_ids, skip, buf = [], [], {}, {}
            for j, ((i, path), entry) in enumerate(
                zip(items, pool.map(droid_data.extract, items), strict=True)
            ):
                if isinstance(entry, str):
                    skip.setdefault(entry, []).append(i)
                    continue
                uid, scene = metadata(path)
                ensure(uid not in used, "Video also present in another part")
                used.add(uid)
                scene_ids.append(scenes.setdefault(scene, len(scenes)))
                first, images = entry
                start.append([i, first])
                for k, x in images.items():
                    buf.setdefault(k, []).append(x)
                if j % 256 == 0:
                    print(part, j + 1, len(start), flush=True)
            arrays = {k: np.concatenate(v) for k, v in buf.items()}
            rows = valid_rows(arrays["episode"], arrays["step"])
            file = out / (part + ".npz")
            store(file, **arrays)
            report[part] = dict(
                starts=start,
                excluded=skip,
                frames=len(arrays["step"]),
                windows=len(rows),
                sha256=digest(file),
                scene=scene_ids,
                seen=[n in training for n in scene_ids],
            )
            print(
                part,
                len(start),
                len(set(scene_ids)),
                len(set(scene_ids) - training),
                int(sum(n not in training for n in scene_ids)),
                flush=True,
            )
            del buf, arrays
    tables = out / "index.json"
    if not tables.exists():
        tables.write_text(json.dumps(report, indent=2) + "\n")
    ensure(audit.record(tables) == report, "Different file list")
    check(report)


def check(record):
    prior = audit.record(REFERENCE)
    ensure(
        record["earlier"] == digest(REFERENCE)
        and record["index"] == droid_data.SHA256
        and record["extractor"] == digest(Path(droid_data.__file__)),
        "Different archive",
    )
    occupied = {i for k in prior for i, _ in prior[k]["starts"]}
    rank = np.random.default_rng(932835).permutation(74896)
    for part, base in zip(PARTS, (0, 1536), strict=True):
        entry = record[part]
        ids = [i for i, _ in entry["starts"]]
        skipped = [v for group in entry["excluded"].values() for v in group]
        expected = rank[base + 384 : base + 1536].tolist()
        ensure(
            len(ids) == len(entry["scene"]) == len(entry["seen"])
            and len(ids) + len(skipped) == 1152,
            "Different examples",
        )
        ensure(
            not occupied.intersection(ids) and set(ids + skipped) == set(expected),
            "Unexpected episode",
        )
        ensure(ids == [v for v in expected if v not in set(skipped)], "Different order")
        ensure(
            entry["frames"] == len(ids) * 48 and entry["windows"] == len(ids) * 38, "Shape changed"
        )
        occupied.update(ids)


def load(part, stats, device, root=ROOT):
    ensure(part in PARTS, "No training use")
    record = audit.record(INDEX)
    check(record)
    ensure(audit.record(root / "droid" / "index.json") == record, "Wrong sensor archive")
    ds = streams.load("droid", part, root=root, stats=stats, device=device, verify=False)
    ensure(ds.sha256 == record[part]["sha256"], "Mismatched pack")
    return ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/hjepa/droid"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    a = p.parse_args()
    build(a.root, a.out, a.workers)
