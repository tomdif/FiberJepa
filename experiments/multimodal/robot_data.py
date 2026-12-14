"""Pack aligned robot observations and commands. No goal state, reward or future metadata.

The standard archive convention stores u[t] at the image where the command
is issued. Only finite, within-episode windows enter sampling. Each split is
assigned to whole episodes before extracting overlapping time windows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .download import digest

DOMAINS = ("pusht", "tworoom", "reacher", "cube")
STATE = {
    "pusht": ("proprio",),
    "tworoom": ("proprio",),
    "reacher": ("qpos", "qvel"),
    "cube": (
        "proprio_effector_pos",
        "proprio_effector_yaw",
        "proprio_gripper_opening",
        "proprio_gripper_vel",
        "proprio_joint_pos",
    ),
}
WINDOW = 8
HISTORY = 2
SPLITS = ("train", "dev", "test")


def ensure(condition, why):
    if not condition:
        raise ValueError(why)


def store(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    for k, v in data.items():
        ensure(v.dtype.kind in "iufb" and np.isfinite(v).all(), k + " not numeric or finite")
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            ensure(
                set(previous.files) == set(data)
                and all(np.array_equal(v, previous[k]) for k, v in data.items()),
                "Output already exists with different values",
            )
    else:
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as f:
            np.savez_compressed(f, **data)
        temp.rename(path)


def valid_rows(episode, step, offset=WINDOW, history=HISTORY):
    """Only select start frames with an uninterrupted history and future."""
    if not (
        episode.ndim == step.ndim == 1
        and episode.shape == step.shape
        and history >= 0
        and offset >= 1
    ):
        raise ValueError("Bad timeline")
    breaks = (episode[1:] != episode[:-1]) | (np.diff(step) != 1)
    epochs = np.concatenate(([0], breaks.cumsum()))
    q = np.arange(history, len(step) - offset)
    return q[epochs[q - history] == epochs[q + offset]]


def groups(ep, task):
    # Preserve exclusions of the legacy image models. All new weights start randomly.
    rng = np.random.default_rng(614342 + DOMAINS.index(task))
    result = {}
    for name, pool, n in zip(SPLITS, (ep.train, ep.val, ep.test), (384, 64, 64), strict=True):
        eligible = pool[
            (ep.lengths[pool] > WINDOW + HISTORY)
            & (ep.offsets[pool] + ep.lengths[pool] <= ep.prefix)
        ]
        chosen = np.sort(rng.permutation(eligible)[:n])
        ensure(len(chosen) >= min(n, 300), "Insufficient episodes")
        result[name] = chosen
    ids = np.concatenate(list(result.values()))
    ensure(
        len(ids) == len(set(ids.tolist())) and not ep.ban[ids].any(),
        "Split overlap or embargoed episode",
    )
    return result


def run(name, data, out):
    import cv2

    from fiber.data import DEFAULT_PREFIX, Archive
    from scripts.small_rgb import small_rgb

    cv2.setNumThreads(1)
    buf = data / f"{name}.rgb112_{DEFAULT_PREFIX[name]}.npy"
    frame_cache = np.load(buf, mmap_mode="r", allow_pickle=False) if buf.exists() else None
    records = {}
    with Archive(name, root=data) as db:
        ep = db.episodes
        h = db._f
        # HDF5 numeric arrays are small compared with the camera stream.
        state = np.concatenate(
            [h[key][: ep.prefix].reshape(ep.prefix, -1) for key in STATE[name]], axis=1
        ).astype(np.float32)
        if name == "reacher":
            # Remove angle wrap discontinuities from encoder inputs.
            state = np.concatenate(
                [np.cos(state[:, :2]), np.sin(state[:, :2]), state[:, 2:]], 1
            ).astype(np.float32)
        contact = (
            np.asarray(h["proprio_gripper_contact"][: ep.prefix], np.float32)
            if name == "cube"
            else None
        )
        for split, ids in groups(ep, name).items():
            indices = np.concatenate(
                [np.arange(ep.offsets[i], ep.offsets[i] + ep.lengths[i]) for i in ids]
            )
            samples = indices[np.linspace(0, len(indices) - 1, num=16, dtype=int)]
            if frame_cache is not None:
                ensure(
                    np.array_equal(frame_cache[samples], small_rgb(db.frames(samples))),
                    "Image cache mismatch",
                )
            rgb = np.empty((len(indices), 64, 64, 3), np.uint8)
            for j in range(0, len(rgb), 512):
                r = indices[j : j + 512]
                images = frame_cache[r] if frame_cache is not None else small_rgb(db.frames(r))
                rgb[j : j + len(r)] = small_rgb(images, size=64)
            episode = ep.ep[indices].astype(np.int32)
            step = ep.st[indices].astype(np.int32)
            rows = valid_rows(episode, step)
            ensure(len(rows) == sum(ep.lengths[ids] - WINDOW - HISTORY), "Temporal alignment")
            arr = dict(
                episode=episode,
                step=step,
                state=state[indices],
                action=db.act[indices].astype(np.float32),
                rgb=rgb,
            )
            if contact is not None:
                arr["touch"] = contact[indices].reshape(-1, 1)
            file = out / name / (split + ".npz")
            store(file, **arr)
            records[split] = dict(
                episodes=ids.tolist(),
                frames=len(rgb),
                windows=len(rows),
                sha256=digest(file),
                fields={k: list(v.shape[1:]) for k, v in arr.items()},
            )
            print(name, split, len(ids), len(rgb), len(rows), file.stat().st_size, flush=True)
    (out / name / "index.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("scratch/joint"))
    a = parser.parse_args()
    for task in a.tasks:
        run(task, a.data, a.out)
