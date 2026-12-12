"""Cache keyframes + 5 Hz relative actions from the public DROID training archives.

Split before reading any frames. Both views and every window of a rollout
belong to the same split. No evaluation video is loaded by this program.
"""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path("data/hjepa/droid")
CSV = BASE / "droid_paths_minus16_256p.csv"
CURATED = Path(
    "research/H-JEPA/h_jepa/droid_assets/droid_clips_waypoint_curated16v2_5fps_gw36.json"
)
OUT = Path("data/clips")
CHUNK = 128
COUNT = 1536
RES = 128
STRIDE = 6
WINDOW = 36
VERSION = "v1"


def episodes():
    paths = [r.split()[0] for r in CSV.read_text().splitlines() if r.strip()]
    assert len(paths) == len(set(paths)) == 74896
    exclude = {
        row["episode_path"].replace("droid_raw", "droid_256p")
        for row in json.loads(CURATED.read_text())
    }
    assert set(paths).isdisjoint(exclude) and len(exclude) == 16
    rank = np.random.default_rng(932835).permutation(len(paths))
    names = ["dev", "confirm", "train"]
    return [(i, paths[i], names[min(k // COUNT, 2)]) for k, i in enumerate(map(int, rank))]


def choose(arm, stride, end, rng):
    """Unconditional window, closing-gripper window and a uniformly spaced window."""
    n = end - stride * WINDOW
    if n < 1:
        return []
    start = int(rng.integers(0, n))
    # Positive changes in closure. Ignore tiny sensing noise.
    f = min(6 * stride, n + stride * WINDOW - 1)
    amount = arm[f:end, 6] - arm[: end - f, 6]
    ok = np.flatnonzero(amount > 0.50)
    if len(ok):
        event = int(rng.choice(ok)) + f // 2
        grasp = int(np.clip(event - int(rng.integers(9, 24)) * stride, 0, n - 1))
        label = 1
    else:
        grasp = int(rng.integers(0, n))
        label = 3
    other = int((start + max(1, n // 2)) % n)
    return [(0, start), (label, grasp), (2, other)]


def diffs(obs):
    xyz = np.diff(obs[:, :3], axis=0)
    angle = Rotation.from_euler("xyz", obs[:, 3:6])
    rot = (angle[1:] * angle[:-1].inv()).as_euler("xyz")
    g = np.diff(obs[:, 6:], axis=0)
    return np.concatenate([xyz, rot, g], axis=1).astype(np.float32)


def get_view(root, meta, tr, idx, view):
    name = meta[("left_mp4_path", "right_mp4_path")[view]].split("recordings/MP4/")[-1]
    if Path(name).name != name:
        raise ValueError("non-local MP4 path")
    ext = tr[f"camera_extrinsics/{name.split('.')[0]}_left"]
    arm = np.concatenate([tr["cartesian_position"], tr["gripper_position"][:, None]], axis=1)
    cap = cv2.VideoCapture(
        str(root / "recordings/MP4" / name), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    try:
        if not cap.isOpened():
            raise ValueError("unreadable video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        stride = math.ceil(fps / 20.0)
        if not 1 <= stride <= 6:
            raise ValueError("out of range fps")
        n = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(arm), len(ext))
        rng = np.random.default_rng([6351, idx, view])
        choice = choose(arm, stride, n, rng)
        if not choice:
            raise ValueError("short")
        sets = [start + np.arange(WINDOW + 1) * stride for _, start in choice]
        frames = set(np.concatenate([x[::STRIDE] for x in sets]).tolist())
        data = {}
        for i in range(max(frames) + 1):
            if not cap.grab():
                raise ValueError("decode")
            if i in frames:
                ok, im = cap.retrieve()
                if not ok or im.shape != (256, 256, 3):
                    raise ValueError("bad frame")
                data[i] = cv2.resize(im, (RES, RES), interpolation=cv2.INTER_AREA)[
                    :, :, ::-1
                ].copy()
        rows = []
        for (flavor, k), ix in zip(choice, sets):
            rgb = np.stack([data[int(i)] for i in ix[::STRIDE]])
            a = diffs(arm[ix])
            if np.isfinite(a).all():
                rows.append((np.asarray([idx, view, flavor, k, stride]), rgb, a))
        return rows
    finally:
        cap.release()


def shard(entry):
    cv2.setNumThreads(1)
    si, part = entry
    split = part[0][2]
    assert all(v[2] == split for v in part)
    folder = OUT / split
    folder.mkdir(exist_ok=True, parents=True)
    base = folder / f"s{si:04d}"
    done = base.with_suffix(".json")
    if done.exists():
        d = json.loads(done.read_text())
        assert d["version"] == VERSION and d["episodes"] == [r[0] for r in part]
        return d["n"], True, {}
    info = []
    errors = Counter()
    for idx, name, _ in part:
        try:
            root = BASE / name
            meta = None
            for p in sorted(root.glob("*.json")):
                d = json.loads(p.read_text())
                if "left_mp4_path" in d:
                    meta = d
                    break
            if meta is None:
                raise ValueError("metadata")
            with np.load(root / "trajectory.npz") as tr:
                for view in (0, 1):
                    try:
                        info.extend(get_view(root, meta, tr, idx, view))
                    except Exception as e:
                        errors[type(e).__name__ + " " + str(e)[:40]] += 1
        except Exception as e:
            errors[type(e).__name__ + " " + str(e)[:40]] += 1
    if not info:
        raise RuntimeError(str(errors))
    rows = np.stack([r[0] for r in info])
    acts = np.stack([r[2] for r in info])
    target = np.lib.format.open_memmap(
        base.with_suffix(".npy"), mode="w+", dtype="uint8", shape=(len(rows), *info[0][1].shape)
    )
    for i, (_, im, _) in enumerate(info):
        target[i] = im
    target.flush()
    del target
    np.savez(base.with_suffix(".npz"), rows=rows, actions=acts)
    summary = dict(
        version=VERSION,
        episodes=[r[0] for r in part],
        split=split,
        n=len(rows),
        issues=dict(errors),
    )
    tmp = base.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary))
    tmp.replace(done)
    return len(rows), False, dict(errors)


def main(opts):
    t = time.monotonic()
    ids = episodes()
    plan = [(k // CHUNK, ids[k : k + CHUNK]) for k in range(0, len(ids), CHUNK)]
    plan = plan[opts.start : opts.stop]
    num, fresh = 0, 0
    issues = Counter()
    with ProcessPoolExecutor(opts.jobs) as ex:
        for (i, part), (n, old, e) in zip(plan, ex.map(shard, plan)):
            num += n
            if not old:
                fresh += n
            issues.update(e)
            if not old and (i % 5 == 0 or i == plan[-1][0]):
                print(
                    i,
                    part[0][2],
                    n,
                    "all",
                    num,
                    "new",
                    fresh,
                    "secs",
                    int(time.monotonic() - t),
                    issues.most_common(4),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    main(p.parse_args())
