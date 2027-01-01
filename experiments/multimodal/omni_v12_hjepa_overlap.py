"""Post-fit contamination screens, never imported by an actor."""

import zlib
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_hjepa_compare import DATA, OUT


def fingerprint(a):
    a = np.rint(a * 10000.0).astype("<i4")
    x = np.lib.stride_tricks.sliding_window_view(a, 8, axis=0)
    return (
        np.ascontiguousarray(x).reshape(len(x), -1).view(np.dtype((np.void, 8 * 4 * a.shape[1]))).reshape(-1)
    )


def run(task):
    cfg = read(OUT / task / "plan.json")["protocol"]
    assert file_digest(DATA / cfg["data"]) == cfg["hash"]
    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
        + [type(np.dtype(t)) for t in ["float32", "int32", "uint8", "float64", "int64"]]
    ):
        items = torch.load(DATA / cfg["data"], weights_only=True, map_location="cpu")["data"]
    if task == "room":
        with h5py.File(DATA / "fourroom_tp35_d1.h5", "r") as db:
            train = np.unique(
                np.concatenate(
                    [read(OUT / "room_models" / f"{s}.json")["episodes"] for s in (3072, 3073, 3074)]
                )
            )
            action = db["action"][:].reshape(-1, 401, 2)[train, :60].reshape(-1, 2)
    else:
        cache = Path("/dev/shm/omni_v12_" + task)
        action = np.load(cache / "actions.npy")
    enc = fingerprint(action.reshape(-1, action.shape[-1]))
    part = []
    for item in items:
        v = item["action"].numpy()
        ok = np.isfinite(v).all(1)
        part.append(fingerprint(v[ok]).reshape(-1))
    ref = np.concatenate(part)
    hits = np.isin(ref, np.unique(enc))
    report = dict(
        task=task,
        plan=file_digest(OUT / task / "plan.json"),
        source=file_digest(Path(__file__)),
        windows=len(ref),
        matched=int(hits.sum()),
        training_windows=len(enc),
    )
    print(task, report)
    if task != "room":
        lookup = {}
        for i, item in enumerate(items):
            for j in [0, -1]:
                x = item["pixels"][j].permute(1, 2, 0).contiguous().numpy()
                y = cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA)
                lookup.setdefault(zlib.crc32(y), []).append((i, j, y))
        rgb = np.load(cache / "rgb.npy", mmap_mode="r").reshape(-1, 112, 112, 3)
        found = []
        for k, x in enumerate(rgb):
            for i, j, y in lookup.get(zlib.crc32(x), []):
                if np.array_equal(x, y):
                    found.append([k, i, j])
        report.update(frame_matches=found, train_frames=len(rgb))
        print(task, len(rgb), len(found))
    save_json(OUT / task / "overlap.json", report)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in ("cube", "pusht", "room"):
        run(name)
