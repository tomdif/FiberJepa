"""Prepare aligned RGB, wrist RGB, robot state, motor commands and instructions."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .download import catalog, digest, fetch
from .robot_data import ensure, store, valid_rows

RNG = 53217794
CHANNELS = ("observation.images.image", "observation.images.image2")
LABELS = ("train", "dev", "test", "new_tasks")


def split(episodes, names):
    rng = np.random.default_rng(RNG)
    held = set(rng.permutation(len(names))[:8].tolist())
    assigned = np.full(len(episodes), -1, dtype=np.int8)
    ids = np.array([names.index(e["tasks"][0]) for e in episodes])
    for task in range(len(names)):
        group = rng.permutation(np.flatnonzero(ids == task))
        ensure(len(group) > 12, "Small task")
        if task in held:
            assigned[group] = 3
        else:
            assigned[group] = 0
            assigned[group[:5]] = 1
            assigned[group[5:10]] = 2
    ensure(np.all(assigned >= 0), "Missing episode assignment")
    return assigned, ids


def parse(file):
    import cv2
    import pyarrow.parquet as pq

    fetch(file, True)
    table = pq.read_table(
        file[1],
        columns=[
            *CHANNELS,
            "observation.state",
            "action",
            "index",
            "frame_index",
            "episode_index",
            "task_index",
        ],
        use_threads=False,
    )
    output = {}
    for col, key in zip(CHANNELS, ("rgb", "wrist"), strict=True):
        arr = np.empty((len(table), 64, 64, 3), np.uint8)
        for j, record in enumerate(table[col].to_pylist()):
            buf = np.frombuffer(record["bytes"], dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            ensure(image.shape == (256, 256, 3), "Invalid frame")
            arr[j] = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        output[key] = arr
    for col, key in [("observation.state", "state"), ("action", "action")]:
        output[key] = np.asarray(table[col].to_pylist(), np.float32)
    for key, col in [
        ("episode", "episode_index"),
        ("step", "frame_index"),
        ("label", "task_index"),
        ("index", "index"),
    ]:
        output[key] = np.array(table[col], np.int32).reshape(-1)
    return output


def build(root, out, workers):
    import cv2
    import pyarrow.parquet as pq

    cv2.setNumThreads(1)
    catalog_files = list(catalog("libero", root))
    for f in catalog_files[:3]:
        fetch(f, True)
    base = root / "libero" / "meta"
    tables = pq.read_table(base / "tasks.parquet").to_pylist()
    ensure([x["task_index"] for x in tables] == list(range(40)), "Task order")
    names = [r["__index_level_0__"] for r in tables]
    ensure(len(set(names)) == 40 and all(len(n.encode()) <= 96 for n in names), "Instructions")
    episodes = pq.read_table(
        base / "episodes/chunk-000/file-000.parquet",
        columns=["tasks", "episode_index", "length", "dataset_from_index", "dataset_to_index"],
    ).to_pylist()
    ensure(
        len(episodes) == 1693
        and all(r["episode_index"] == i and len(r["tasks"]) == 1 for i, r in enumerate(episodes)),
        "Episode metadata",
    )
    bins, ids = split(episodes, names)
    starts = np.array([r["dataset_from_index"] for r in episodes])
    lengths = np.array([r["length"] for r in episodes])
    n = int(lengths.sum())
    ensure(
        n == 273465
        and np.array_equal(starts, np.cumsum(lengths) - lengths)
        and np.array_equal(starts + lengths, [r["dataset_to_index"] for r in episodes]),
        "Timeline",
    )
    split_id = np.repeat(bins, lengths)
    sizes = np.bincount(split_id)
    where = np.zeros(n, np.int64)
    for i in range(len(LABELS)):
        where[split_id == i] = np.arange(sizes[i])
    grouped = [{} for _ in LABELS]
    head = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bounded outstanding parquet decodes. Preserve canonical row order.
        files = catalog_files[3:]
        for i in range(0, len(files), workers):
            for data in pool.map(parse, files[i : i + workers]):
                r = data.pop("index")
                ep = data["episode"]
                ensure(np.array_equal(r, np.arange(head, head + len(r))), "File join")
                ensure(
                    np.array_equal(data["step"], r - starts[ep])
                    and np.all(data["step"] >= 0)
                    and np.all(data["step"] < lengths[ep]),
                    "Frame timestamps",
                )
                ensure(np.array_equal(data["label"], ids[ep]), "Language join")
                for k, dest in enumerate(grouped):
                    take = split_id[r] == k
                    for key, x in data.items():
                        if key not in dest:
                            dest[key] = np.empty((sizes[k], *x.shape[1:]), x.dtype)
                        dest[key][where[r[take]]] = x[take]
                head += len(r)
            if i % (10 * workers) == 0:
                print(head, "of", n, "images from each camera", flush=True)
    ensure(head == n, "Incomplete data")
    out = out / "libero"
    index = {}
    for label, arrays in zip(LABELS, grouped, strict=True):
        rows = valid_rows(arrays["episode"], arrays["step"])
        unique = np.unique(arrays["episode"])
        file = out / (label + ".npz")
        store(file, **arrays)
        index[label] = dict(
            episodes=unique.tolist(),
            frames=len(arrays["episode"]),
            windows=len(rows),
            classes=np.unique(arrays["label"]).tolist(),
            sha256=digest(file),
        )
        print(label, len(unique), len(rows), file.stat().st_size, flush=True)
    (out / "labels.json").write_text(json.dumps(names, indent=2) + "\n")
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    build(**vars(p.parse_args()))
