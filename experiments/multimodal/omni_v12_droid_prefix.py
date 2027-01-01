"""Test frozen camera predictors with six temporally separated actions from one video.

The external raw recordings have one fewer video frame than logged actions.
Use ordinal alignment, no time-lag sweep. Each prediction has four old motion
references. The temporal controls cannot use the scored future as a reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_motion as motion
from . import omni_v12_droid_transport as mt
from .omni_v12_cache import file_digest, save_json


def fingerprints(u):
    keys = set()
    for i in range(len(u) - 7):
        x = u[i : i + 8, :6]
        if np.linalg.norm(x) > 0.25:
            keys.add(hashlib.sha256(np.rint(x * 1e4).astype("<i4").tobytes()).digest())
    return keys


def windows(length, seed, count=12):
    # Four nonoverlapping reference blocks shared by all six candidates
    # and every query. No candidate can occur in the calibration prefix.
    rng = np.random.default_rng(seed)
    starters = np.arange(32, length - 2 * mt.BLOCK - 5 * (mt.BLOCK - 1))
    if len(starters) < 6:
        raise ValueError("Short recording")
    groups = []
    for _ in range(count):
        ids = np.sort(rng.choice(starters, 6, replace=False)) + np.arange(6) * (mt.BLOCK - 1)
        groups.append(rng.permutation(ids).tolist())
    return groups


def extract(path, nframes):
    import cv2

    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    frames = []
    try:
        for i in range(nframes):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("short stream")
            if i % 2 == 0:
                small = cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    flow = np.stack(
        [
            motion.compress(cv2.calcOpticalFlowFarneback(x, y, None, 0.5, 3, 15, 3, 5, 1.2, 0))
            for x, y in zip(frames, frames[4:])
        ]
    )
    if not np.isfinite(flow).all():
        raise ValueError("nonfinite flow")
    return mt.flow_summary(torch.tensor(flow, dtype=torch.float32))


@torch.inference_mode()
def score(model, x, v, spec, mode):
    ix = torch.tensor(spec)
    ids = ix.flatten()
    actions = x[ix].repeat_interleave(6, 0)
    # Shared random order for the six candidates within each query set. The
    # row order is not a model input. Recompute a prediction at each start.
    ref_idx = np.tile(np.arange(0, 16, 4), (len(ids), 1))
    if not np.all(ref_idx + 4 <= ids.numpy()[:, None] - 16):
        raise ValueError("late ref")
    old = x[ref_idx]
    visual = v[ref_idx]
    if mode == "permute":
        visual = visual.roll(1, 1)
    if mode == "blind":
        visual = torch.zeros_like(visual)
    prev = v[ids - 4]
    actual = v[ids]
    if mode == "past":
        actual = prev
    if mode == "blind":
        actual = torch.zeros_like(actual)
        prev = torch.zeros_like(prev)
    pred = model.predict(actions, prev, old, visual)
    feat = model.embed(actual)
    sim = (pred * feat[:, None]).sum(-1)
    if not sim.isfinite().all():
        raise ValueError("bad similarity")
    expected = torch.arange(len(ids)) % 6
    hits = sim.argmax(1) == expected
    return dict(wins=int(hits.sum()), n=len(ids), choices=sim.argmax(1).tolist())


def run(a):
    import cv2
    import h5py
    import pyarrow.parquet as pq

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    initial = Path("scratch/droid100_real_robot/data/chunk-000/file-000.parquet")
    table = pq.read_table(initial, columns=["episode_index", "action"])
    act = np.array(table["action"].to_pylist(), dtype=np.float32)
    ep = np.asarray(table["episode_index"])
    hashes = set()
    for j in np.unique(ep):
        hashes.update(fingerprints(act[ep == j]))
    ckpts = {}
    scale = None
    names = ("static", "transport")
    seeds = (0, 1, 42)
    for seed in seeds:
        p = a.base / f"reflected_fixed_s{seed}"
        trained = json.loads((p / "result.json").read_text())
        this = np.asarray(json.loads((p / "plan.json").read_text())["scale"], dtype="float32")
        if scale is not None and not np.array_equal(scale, this):
            raise ValueError("different scaler")
        scale = this
        for label in names:
            ck = p / (label + ".pt")
            sha = file_digest(ck)
            if sha != trained[label]["sha256"]:
                raise ValueError("weight mismatch")
            ckpts[f"{seed}_{label}"] = sha
    descriptors = []
    raw = []
    paths = sorted(a.data.rglob("trajectory.h5"))
    if len(paths) != 16:
        raise ValueError("Expected 16 raw episodes")
    for i, path in enumerate(paths):
        videos = list(path.parent.rglob("*.mp4"))
        if len(videos) != 1:
            raise ValueError("ambiguous video")
        video = videos[0]
        with h5py.File(path, "r") as f:
            vel = f["action/cartesian_velocity"][:]
            grip = f["action/gripper_position"][:].reshape(-1, 1)
        if len(fingerprints(vel) & hashes):
            raise ValueError("possible previously seen raw sequence")
        full = np.concatenate([vel, 1.0 - 2 * grip], axis=-1).astype("float32")
        if not np.isfinite(full).all():
            raise ValueError("nonfinite action")
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n + 1 != len(vel):
            raise ValueError("camera length")
        # Use the two actions corresponding to each subsampled video frame.
        u = np.stack([full[j : j + 2].mean(0) for j in range(0, n, 2)])
        groups = windows(len(u), 37559 + i)
        descriptors.append(
            dict(id=i, n_frames=n, video=file_digest(video), trajectory=file_digest(path), indices=groups)
        )
        raw.append((video, u))
    protocol = dict(
        source=file_digest(Path(__file__)),
        dependencies=[file_digest(Path(k.__file__)) for k in (motion, mt)],
        weights=ckpts,
        parquet=file_digest(initial),
        seed_ids=list(seeds),
        recordings=descriptors,
        primary="fixed 0,4,8,12 references, tests start at 32. Same 16 recordings resampled, context minus static",
        assumptions="velocity + one minus gripper position. Use ordinal frame index without lag fitting. Fixed stride 2.",
        past_gap=16,
    )
    fp = a.out / "plan.json"
    if fp.exists() and json.loads(fp.read_text()) != protocol:
        raise ValueError("changed protocol")
    save_json(fp, protocol)
    print("Frozen", file_digest(fp), flush=True)
    models = {}
    for seed in seeds:
        for k in names:
            m = mt.MotionJEPA(k == "transport")
            m.load_state_dict(
                torch.load(
                    a.base / f"reflected_fixed_s{seed}" / (k + ".pt"), weights_only=True, map_location="cpu"
                )
            )
            models[f"{seed}_{k}"] = m.eval()
    results = []
    for info, (video, commands) in zip(descriptors, raw, strict=True):
        x = mt.controls(commands, scale)
        v = extract(video, info["n_frames"])
        cache = Path("scratch/v12_droid/prefix16")
        cache.mkdir(exist_ok=True, parents=True)
        np.savez(cache / f"{len(results)}.npz", x=x.numpy(), v=v.numpy())
        row = {
            key: {
                mode: score(m, x, v, info["indices"], mode) for mode in ("normal", "past", "permute", "blind")
            }
            for key, m in models.items()
        }
        results.append(row)
        save_json(a.out / "episodes.json", results)
        print(
            len(results),
            {
                k: [
                    round(100 * np.mean([r[f"{s}_{k}"][m]["wins"] / 72 for s in seeds for r in results]), 2)
                    for m in ("normal", "past", "permute", "blind")
                ]
                for k in names
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data/hjepa/droid/droid_raw"))
    p.add_argument("--base", type=Path, default=Path("results/multimodal/omni_v12/droid"))
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/droid/prefix16"))
    run(p.parse_args())
