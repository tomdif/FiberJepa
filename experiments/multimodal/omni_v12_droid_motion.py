"""Extract motion targets and past calibration clips for DROID-100.

The only framewise inputs read here are real RGB and action. Reuse the
published internal evaluation's episode list and stride. Optical flow is a
fixed image transform, so this is a separate method from a raw RGB encoder.
A motion target at t represents a transition ending at t + BLOCK.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json

BLOCK = 4
HOLDOUT = Path("results/multimodal/omni_v10/v10_real_robot_droid_v3_2_sym.json")
SOURCE = Path("scratch/droid100_real_robot")


def compress(field):
    import cv2

    # Retain both mean and the energy-weighted direction of fast patches.
    # Subtract the median over every spatial location to reduce camera drift.
    field = field - np.median(field.reshape(-1, 2), axis=0)
    mag = np.linalg.norm(field, axis=-1, keepdims=True)
    stats = np.concatenate([field, field * mag, mag, mag**2], axis=-1)
    small = cv2.resize(stats, (14, 14), interpolation=cv2.INTER_AREA)
    return small.astype(np.float16)


def episode_data(parquet, ids):
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["episode_index", "frame_index", "action"])
    ep = np.asarray(table["episode_index"])
    frame = np.asarray(table["frame_index"])
    commands = np.array(table["action"].to_pylist(), dtype=np.float32)
    if commands.shape != (len(ep), 7) or not np.isfinite(commands).all():
        raise ValueError("Invalid actions")
    commands[:, 6] = 2 * commands[:, 6] - 1
    keep = []
    acts = []
    for i in ids:
        idx = np.flatnonzero(ep == i)
        if not np.all(np.diff(idx) == 1) or not np.array_equal(frame[idx], np.arange(len(idx))):
            raise ValueError("Episode is not contiguous")
        sub = idx[idx % 2 == 0]
        keep.append(sub)
        acts.append(np.stack([commands[j : min(j + 2, idx[-1] + 1)].mean(0) for j in sub]))
    return len(ep), keep, acts


def extract(source, dest, camera, ids, total, keep):
    import cv2

    output = dest / f"cam{camera}.npz"
    video = source / f"videos/observation.images.exterior_image_{camera}_left/chunk-000/file-000.mp4"
    digest = file_digest(video)
    if output.exists() and output.with_suffix(".json").exists():
        prior = json.loads(output.with_suffix(".json").read_text())
        if prior["data"] != file_digest(output) or prior["video"] != digest:
            raise ValueError("Stale extraction")
        return
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(video),
            "-frames:v",
            str(total),
            "-vf",
            "scale=224:224",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )
    frames = np.empty((sum(map(len, keep)), 112, 112), np.uint8)
    n = 0
    wanted = set(np.concatenate(keep))
    try:
        for i in range(total):
            buf = proc.stdout.read(224 * 224 * 3)
            if len(buf) != 224 * 224 * 3:
                raise ValueError(f"Short video {camera} {i}")
            if i in wanted:
                rgb = np.frombuffer(buf, dtype=np.uint8).reshape(224, 224, 3)
                small = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
                frames[n] = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                n += 1
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode or n != len(frames):
        raise RuntimeError("Invalid video")
    flow = np.zeros((n, 14, 14, 6), np.float16)
    offset = 0
    for j, (eid, idx) in enumerate(zip(ids, keep, strict=True)):
        for t in range(offset, offset + len(idx) - BLOCK):
            field = cv2.calcOpticalFlowFarneback(frames[t], frames[t + BLOCK], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow[t] = compress(field)
        offset += len(idx)
        if j % 10 == 0:
            print("view", camera, "episode", eid, "frames", offset, flush=True)
    if not np.isfinite(flow).all():
        raise ValueError("Bad flow")
    tmp = output.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, flow=flow, gray=frames)
    os.replace(tmp, output)
    save_json(output.with_suffix(".json"), dict(data=file_digest(output), video=digest, n=n, view=camera))


def build(a):
    import cv2

    cv2.setNumThreads(1)
    protocol = json.loads(HOLDOUT.read_text())
    train = protocol["train_episode_ids"]
    if train != list(range(68)) or min(protocol["heldout_episode_ids"]) < 68:
        raise RuntimeError("Different protocol")
    ids = train if a.split == "development" else protocol["heldout_episode_ids"]
    dst = a.out / a.split
    dst.mkdir(parents=True, exist_ok=True)
    path = a.source / "data/chunk-000/file-000.parquet"
    total, keep, acts = episode_data(path, ids)
    meta = dict(
        ids=ids,
        sizes=list(map(len, acts)),
        split=a.split,
        block=BLOCK,
        stride=2,
        source=file_digest(Path(__file__)),
        actions=file_digest(path),
        groups=file_digest(HOLDOUT),
        inputs=["action", "camera1", "camera2"],
    )
    index = dst / "meta.json"
    if index.exists() and json.loads(index.read_text()) != meta:
        raise ValueError("Collection provenance changed")
    save_json(index, meta)
    if not (dst / "commands.npy").exists():
        with (dst / "commands.partial").open("wb") as f:
            np.save(f, np.concatenate(acts), allow_pickle=False)
        os.replace(dst / "commands.partial", dst / "commands.npy")
    if not np.array_equal(np.load(dst / "commands.npy", allow_pickle=False), np.concatenate(acts)):
        raise ValueError("Commands corrupted")
    for cam in (1, 2):
        extract(a.source, dst, cam, ids, total, keep)
    save_json(
        dst / "complete.json",
        {f.name: file_digest(f) for f in sorted(dst.glob("*")) if f.name != "complete.json"},
    )
    print("Complete", a.split, len(ids), sum(map(len, keep)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=Path("scratch/v12_droid"))
    p.add_argument("--split", choices=["development", "test"], default="development")
    build(p.parse_args())
