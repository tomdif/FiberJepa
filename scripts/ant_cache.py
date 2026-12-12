"""Cache AntMaze training RGB and the 27 proprioceptive channels used by H-JEPA.

Never read privileged XY positions. Training pixel indices are uniformly spaced.
"""

import argparse
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--stride", default=5, type=int)
    o = p.parse_args()
    d = Path("data/hjepa")
    name = "visual_antmaze_medium_" + (
        "explore_stitch_train" if o.split == "train" else "stitch_val"
    )
    out = d / ("ant_" + o.split)
    out.mkdir(exist_ok=True)
    t = time.monotonic()
    with h5py.File(d / (name + ".h5")) as f:
        e = f["ep_len"][:]
        np.save(out / "ep_len.npy", e)
        b = int(e.sum())
        print(
            "episodes", len(e), "N", b, "length", np.unique(e)[:5], "stride", o.stride, flush=True
        )
        for k, v in [("action", f["action"]), ("vel", f["qvel"]), ("body", f["qpos"])]:
            j = 2 if k == "body" else 0
            data = np.lib.format.open_memmap(
                out / (k + ".npy"), "w+", np.float32, shape=(b, v.shape[-1] - j)
            )
            for i in range(0, b, 50000):
                data[i : i + 50000] = v[i : i + 50000, j:]
            data.flush()
            print(k, data.shape, np.nanstd(data, 0).round(3), flush=True)
            del data
        rgb = np.lib.format.open_memmap(
            out / f"rgb{o.stride}.npy",
            "w+",
            np.uint8,
            shape=((b + o.stride - 1) // o.stride, 64, 64, 3),
        )
        block = 5000
        assert block % o.stride == 0
        im = f["pixels"]
        for i in range(0, b, block):
            rgb[i // o.stride : (i + block) // o.stride] = im[i : i + block][:: o.stride]
            if i % 500000 == 0:
                print(i, "elapsed", time.monotonic() - t, flush=True)
        rgb.flush()
