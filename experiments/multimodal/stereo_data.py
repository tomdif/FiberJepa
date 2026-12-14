"""Pack synchronized wrist video, past stereo waveforms and real robot observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.stereo import StereoFeatures

from .download import digest, fetch
from .robot_data import ensure, store, valid_rows
from .soundact import files

TRAJECTORIES = (86, 80, 70, 75)
STEPS = (24332, 36431, 36597, 39594)
RESERVED = (
    (6, 7, 17, 35, 52, 59, 61, 71, 81),
    (3, 16, 18, 26, 51, 52, 62, 67),
    (5, 6, 29, 43, 50, 59, 67),
    (6, 8, 18, 29, 45, 47, 57, 72),
)
INTERVAL = 4
PAST = 8


def groups():
    """Honor every official evaluation episode. Sample development from the remainder."""
    result = {"train": [], "dev": [], "test": []}
    for task, (n, test) in enumerate(zip(TRAJECTORIES, RESERVED, strict=True)):
        rest = sorted(set(range(n)) - set(test))
        dev = np.random.default_rng(60222157 + task).choice(rest, len(test), replace=False)
        train = sorted(set(rest) - set(dev))
        for name, part in (("train", train), ("dev", sorted(dev.tolist())), ("test", test)):
            result[name].extend((task, i) for i in part)
    all_pairs = [k for v in result.values() for k in v]
    ensure(len(set(all_pairs)) == len(all_pairs) == 311, "Overlapping partitions")
    return result


def encode_audio(raw, idx, encoder):
    """Raw [frames,2,2400]. Audio for frame j uses [j-8,j), never j or later."""
    selected = idx[idx >= PAST]
    features = np.zeros((len(idx), 64, 64, 2), dtype=np.uint8)
    if len(selected):
        windows = selected[:, None] + np.arange(-PAST, 0)
        pcm = raw[windows].transpose(0, 2, 1, 3).reshape(-1, 2, 19200)
        features[idx >= PAST] = encoder(torch.from_numpy(pcm)).numpy()
    return features


def prep(task, source, encoder):
    import cv2
    import zarr
    from imagecodecs.numcodecs import register_codecs
    from scipy.spatial.transform import Rotation

    register_codecs()
    with zarr.ZipStore(str(source), mode="r") as archive:
        group = zarr.open_group(archive, mode="r")
        db = group["data"]
        end = group["meta/episode_ends"][:]
        ensure(
            len(end) == TRAJECTORIES[task] and end[-1] == STEPS[task] and (np.diff(end) > 40).all(),
            "Episode boundaries",
        )
        n = int(end[-1])
        pose = db["robot0_eef_pos"][:]
        angles = db["robot0_eef_rot_axis_angle"][:]
        grip = db["robot0_gripper_width"][:]
        rotation = Rotation.from_rotvec(angles).as_matrix()[:, :, :2].reshape(-1, 6)
        state = np.column_stack((pose, rotation, grip)).astype(np.float32)
        ensure(state.shape == (n, 10) and np.isfinite(state).all(), "Arm channels")
        images = db["camera0_rgb"]
        ensure(images.shape == (n, 224, 224, 3) and images.dtype == np.uint8, "Wrist camera")
        for ep, (s, e) in enumerate(zip(np.r_[0, end[:-1]], end, strict=True)):
            idx = np.arange(0, e - s, INTERVAL)
            frame = s + idx
            raw = np.stack([db[f"mic_{j}"][s:e].astype(np.float32) for j in range(2)], 1)
            ensure(raw.shape == (e - s, 2, 2400) and np.isfinite(raw).all(), "Audio timeline")
            x = encode_audio(raw, idx, encoder)
            rgb = np.stack(
                [cv2.resize(images[int(i)], (64, 64), interpolation=cv2.INTER_AREA) for i in frame]
            )
            yield (
                ep,
                dict(
                    episode=np.full(len(idx), task * 1000 + ep, np.int32),
                    step=np.arange(len(idx), dtype=np.int32),
                    state=state[frame],
                    audio=x,
                    rgb=rgb,
                ),
            )
            if (ep + 1) % 20 == 0:
                print("task", task + 1, ep + 1, "episodes", flush=True)


def run(root, out):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    encoder = StereoFeatures()
    all_data = {}
    for task, f in enumerate(files(root)):
        fetch(f, True)
        for ep, x in prep(task, f[1], encoder):
            all_data[task, ep] = x
    out = out / "soundact"
    report = {}
    for split, keys in groups().items():
        arr = {k: np.concatenate([all_data[pair][k] for pair in keys]) for k in all_data[keys[0]]}
        rows = valid_rows(arr["episode"], arr["step"])
        ensure((arr["step"][rows] * INTERVAL >= PAST).all(), "Unsafe audio prefix")
        file = out / (split + ".npz")
        store(file, **arr)
        report[split] = dict(
            episodes=[list(pair) for pair in keys],
            frames=len(arr["step"]),
            windows=len(rows),
            sha256=digest(file),
        )
        print(split, len(keys), len(rows), digest(file), flush=True)
    (out / "index.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    run(**vars(p.parse_args()))
