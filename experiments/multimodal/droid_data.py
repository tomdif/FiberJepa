"""Real robot clips for passive prediction without future motor information.

Use paired external cameras, full-episode splits and measured arm state.
The public copy has no synchronized issued actions. In particular, do not
use finite differences of future poses as a stand-in for an action plan.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .download import digest
from .robot_data import ensure, store, valid_rows

COUNT = {"train": 3072, "dev": 384, "test": 384}
FRAMES = 48
SAMPLE = 2
CSV = "droid_paths_minus16_256p.csv"
SHA256 = "d6ea11a10d2401e145cce1105508687d381baec54064ebf59a2bd92d0ef2ba5c"


def groups(root):
    # Use the same exclusion file and permutation as scripts/cache_droid.py.
    f = root / CSV
    ensure(digest(f) == SHA256, "Unrecognized DROID episode list")
    paths = [r.split()[0] for r in f.read_text().splitlines() if r.strip()]
    ensure(len(paths) == len(set(paths)) == 74896, "Coverage")
    rank = np.random.default_rng(932835).permutation(len(paths))
    parts = {"dev": rank[:1536], "test": rank[1536:3072], "train": rank[3072:]}
    return {s: [(int(i), root / paths[i]) for i in idx[: COUNT[s]]] for s, idx in parts.items()}


def camera(name, idx):
    import cv2

    video = cv2.VideoCapture(str(name), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    frames = []
    try:
        if not video.isOpened():
            return None
        for i in range(idx[-1] + 1):
            if not video.grab():
                return None
            if i == idx[len(frames)]:
                ok, bgr = video.retrieve()
                if not ok or bgr.shape != (256, 256, 3):
                    return None
                frames.append(cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        return np.stack(frames)
    finally:
        video.release()


def extract(entry):
    import cv2

    cv2.setNumThreads(1)
    ep, base = entry
    meta = None
    for p in sorted(base.glob("*.json")):
        candidate = json.loads(p.read_text())
        if "left_mp4_path" in candidate:
            meta = candidate
            break
    if not meta or "right_mp4_path" not in meta:
        return "metadata"
    if not (base / "trajectory.npz").is_file():
        return "trajectory"
    with np.load(base / "trajectory.npz", allow_pickle=False) as tr:
        pose = tr["cartesian_position"]
        grip = tr["gripper_position"]
    ensure(pose.shape == (len(grip), 6) and grip.ndim == 1, "Pose channels")
    available = len(pose) - (FRAMES - 1) * SAMPLE
    if available <= 0:
        return "short"
    first = int(np.random.default_rng([5202781, ep]).integers(available))
    idx = first + SAMPLE * np.arange(FRAMES)
    theta = pose[idx, 3:]
    state = np.column_stack([pose[idx, :3], np.sin(theta), np.cos(theta), grip[idx]]).astype(
        np.float32
    )
    if not np.isfinite(state).all():
        return "nonfinite"
    out = dict(
        state=state, step=np.arange(FRAMES, dtype=np.int32), episode=np.full(FRAMES, ep, np.int32)
    )
    for key, view in (("rgb", "left"), ("wrist", "right")):
        # "wrist" is the shared auxiliary-view slot. BOTH DROID cameras are external.
        name = meta[view + "_mp4_path"].split("recordings/MP4/")[-1]
        ensure(Path(name).name == name and name.endswith(".mp4"), "Invalid camera filename")
        data = camera(base / "recordings" / "MP4" / name, idx)
        if data is None:
            return "video"
        out[key] = data
    return first, out


def build(root, out, workers):
    out = out / "droid"
    report = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, items in groups(root).items():
            start = []
            skip = {}
            buf = {}
            end = 0
            for j, ((ep, _), record) in enumerate(
                zip(items, pool.map(extract, items), strict=True)
            ):
                if isinstance(record, str):
                    skip.setdefault(record, []).append(ep)
                    continue
                s, tensors = record
                start.append([ep, s])
                for k, x in tensors.items():
                    if k not in buf:
                        buf[k] = np.empty((len(items) * FRAMES, *x.shape[1:]), x.dtype)
                    buf[k][end : end + FRAMES] = x
                end += FRAMES
                if j % 256 == 0:
                    print(split, j + 1, "scanned,", len(start), "usable", flush=True)
            ensure(len(start) >= 0.5 * len(items), "Missing video archive")
            data = {k: v[:end] for k, v in buf.items()}
            rows = valid_rows(data["episode"], data["step"])
            path = out / (split + ".npz")
            store(path, **data)
            report[split] = dict(
                starts=start, excluded=skip, frames=end, windows=len(rows), sha256=digest(path)
            )
            print(split, len(start), end, len(rows), flush=True)
    (out / "index.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/hjepa/droid"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    build(**vars(p.parse_args()))
