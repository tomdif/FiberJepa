import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def run(count, val):
    if count in (4, 8):
        from fiber.multi.large import project
        from fiber.multi.scene import extract
    else:
        from fiber.multi.vision import extract, project
    cv2.setNumThreads(1)
    src = Path("data/multi") / (f"rgb{count}" + ("_val" if val else ""))
    im = np.load(src / "rgb.npy", mmap_mode="r")
    with np.load(src / "obs.npz") as f:
        obs = f["obs"]
    blocks = obs[:, 19:].reshape(len(obs), count, 9)
    xyz = blocks[:, :, :3] / 10 + np.array([0.425, 0, 0])
    q = project(xyz)
    yaw = 4 * np.arctan2(blocks[:, :, 8], blocks[:, :, 7])
    sup = np.rint((xyz[:, :, 2] - 0.02) / 0.04).clip(0, 3).astype(int)
    crops = np.empty((len(obs), count, 32, 32, 4), np.uint8)
    uv = np.zeros((len(obs), count, 2), np.float32)
    t = time.monotonic()
    for i, a in enumerate(im):
        crops[i], uv[i] = extract(a, count)
    err = q - uv
    bad = (np.abs(err).max(-1) > 7.0) | (np.abs(xyz[:, :, 2] - (sup * 0.04 + 0.02)) > 0.005)
    sup[bad] = 4
    print(
        src,
        np.bincount(sup.reshape(-1)),
        "hidden/missing",
        bad.mean(0),
        "t",
        time.monotonic() - t,
        flush=True,
    )
    np.savez(
        src / "crop.npz",
        xy4=np.concatenate([err, np.cos(yaw)[..., None], np.sin(yaw)[..., None]], -1).astype(
            np.float32
        ),
        sup=sup,
        uv=uv,
        crops=crops,
        xyz=xyz.astype(np.float32),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, nargs="+", default=[2, 3])
    p.add_argument("--val-only", action="store_true")
    args = p.parse_args()
    for v in (True,) if args.val_only else (True, False):
        for n in args.count:
            run(n, v)
