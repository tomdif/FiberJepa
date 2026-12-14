"""CRIA wrist camera, measured pose, controller targets and lagged raw force/torque.

The loader never requests task, anomaly, success, interaction or source labels.
Entire tasks and episodes are partitioned before any frames are decoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .cria import EPISODES, catalog
from .download import digest, fetch
from .robot_data import ensure, store, valid_rows

SEED = 201792476
SPLITS = ("train", "dev", "test", "novel_contact")
FIELDS = (
    "action",
    "frame_index",
    "episode_index",
    "observation.state.ee_pose",
    "observation.state.ee_pose_cmd",
    "observation.state.gripper_state",
    "observation.state.wrench_raw_chunk",
    "observation.state.wrench_chunk_valid_len",
)


def groups(records):
    rng = np.random.default_rng(SEED)
    tasks = sorted({k[0] for k in records})
    family = sorted({t.split("/")[0] for t in tasks})
    ensure(len(tasks) == 18 and len(family) == 5, "Task catalog")
    held = {str(rng.choice([t for t in tasks if t.startswith(g + "/")])) for g in family}
    split = {s: [] for s in SPLITS}
    for task in tasks:
        episodes = sorted(k[1] for k in records if k[0] == task)
        if task in held:
            split["novel_contact"].extend((task, j) for j in episodes)
            continue
        perm = rng.permutation(episodes)
        size = max(1, round(len(perm) * 0.125))
        for name, part in zip(
            ("dev", "test", "train"),
            (perm[:size], perm[size : 2 * size], perm[2 * size :]),
            strict=True,
        ):
            split[name].extend((task, int(j)) for j in sorted(part))
    keys = [k for v in split.values() for k in v]
    ensure(len(keys) == len(set(keys)) == EPISODES and set(keys) == set(records), "Split integrity")
    return split


def previous_force(raw, counts):
    """At t use only raw samples assigned to the completed interval t-1.

    Return explicit validity so that a missing interval breaks the timeline.
    """
    n = len(counts)
    ensure(
        raw.shape == (n, 4, 6)
        and counts.shape == (n,)
        and (counts >= 0).all()
        and (counts <= 4).all(),
        "Wrench shape",
    )
    keep = np.arange(4)[None, :] < counts[:, None]
    clean = np.where(keep[:, :, None], raw, 0.0)
    ensure(np.isfinite(clean).all(), "Nonfinite force")
    force = clean.sum(1, dtype=np.float64) / counts[:, None].clip(min=1)
    return np.vstack([np.zeros((1, 6)), force[:-1]]).astype(np.float32), np.r_[
        False, counts[:-1] > 0
    ]


def read(entry):
    import cv2
    import pyarrow.parquet as pq

    group, pair, items = entry
    for file in items.values():
        fetch(file, True)
    table = pq.read_table(items["parquet"][1], columns=list(FIELDS), use_threads=False)
    n = len(table)

    def col(key, dtype=np.float32):
        return np.asarray(table[key].to_pylist(), dtype=dtype)

    def signal(key):
        return col("observation.state." + key)

    t = col("frame_index", np.int32).reshape(-1)
    ensure(
        np.array_equal(t, np.arange(n)) and (col("episode_index").reshape(-1) == pair[1]).all(),
        "Episode chronology",
    )
    force, keep = previous_force(
        signal("wrench_raw_chunk"),
        col("observation.state.wrench_chunk_valid_len", np.int32).reshape(-1),
    )
    pose = signal("ee_pose")
    gripper = signal("gripper_state").reshape(-1, 1)
    u = col("action")
    ensure(
        u.shape == (n, 8)
        and pose.shape == (n, 7)
        and np.allclose(u[:, :7], signal("ee_pose_cmd"), rtol=0, atol=1e-5),
        "Expected recorded pose setpoints",
    )
    state = np.column_stack([pose, gripper])
    ensure(np.isfinite(state).all() and np.isfinite(u).all(), "Bad measurements")
    source = hashlib.sha256(state.tobytes() + u.tobytes()).hexdigest()
    capture = cv2.VideoCapture(str(items["mp4"][1]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        ensure(capture.isOpened(), "Unreadable wrist video")
        rgb = np.empty((n, 64, 64, 3), np.uint8)
        for j in range(n):
            ok, bgr = capture.read()
            ensure(ok and bgr.shape == (192, 256, 3), "Wrist frame mismatch")
            rgb[j] = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        ensure(not capture.grab(), "Excess video frames")
    finally:
        capture.release()
    result = dict(
        state=state[keep],
        action=u[keep],
        touch=force[keep],
        step=t[keep],
        rgb=rgb[keep],
        episode=np.full(int(keep.sum()), group, np.int32),
    )
    return source, result, n


def run(root, out, workers):
    import cv2

    cv2.setNumThreads(1)
    registry = catalog(root)
    out = out / "cria"
    by_key = {p: i for i, p in enumerate(sorted(registry))}
    index = {}
    occurrences = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, keys in groups(registry).items():
            frames = 0
            parts = []
            for j in range(0, len(keys), 16):
                jobs = [(by_key[k], k, registry[k]) for k in keys[j : j + 16]]
                for (i, p, _), (key, data, n) in zip(jobs, pool.map(read, jobs), strict=True):
                    ensure(
                        key not in occurrences,
                        f"Repeated pose/command trace across {p} and {occurrences.get(key)}",
                    )
                    occurrences[key] = p
                    frames += n
                    parts.append(data)
                if j % 128 == 0:
                    print(split, len(parts), "trajectories", frames, "frames", flush=True)
            packed = {k: np.concatenate([item[k] for item in parts]) for k in parts[0]}
            del parts
            rows = valid_rows(packed["episode"], packed["step"])
            path = out / (split + ".npz")
            store(path, **packed)
            index[split] = dict(
                episodes=[by_key[k] for k in keys],
                tasks=sorted({k[0] for k in keys}),
                source_frames=frames,
                frames=len(packed["step"]),
                windows=len(rows),
                sha256=digest(path),
            )
            print("recorded", split, len(rows), "windows", flush=True)
            del packed
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    run(**vars(p.parse_args()))
