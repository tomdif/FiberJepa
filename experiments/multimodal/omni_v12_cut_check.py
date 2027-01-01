"""Measure preprocessing differences across the two installations of OpenCV."""

import json
from pathlib import Path

import cv2
import numpy as np

from . import omni_v12_cut_fields as src
from .omni_v12_cache import file_digest, save_json

OUT = src.META.parent / "cut_check"
CACHE = Path("scratch/v12_cut_check")


def run():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    pairs = [(j, j + 1) for j in range(10)] + [(j + 1, j) for j in range(4, 10)]
    for view in ("exterior", "other", "wrist"):
        name = "batch0_" + view
        f = Path("scratch/v12_triview_windows") / (name + ".npz")
        source = src.META.parent.parent / "triview_cameras" / (name + ".json")
        r = json.loads(source.read_text())
        assert r["sha"] == file_digest(f)
        dest = OUT / (name + ".json")
        cache = CACHE / (name + ".npz")
        if dest.exists():
            assert json.loads(dest.read_text())["sha"] == file_digest(cache)
            continue
        with np.load(f, allow_pickle=False) as z:
            imgs = z["rgb"]
        rgb = np.stack(
            [cv2.resize(v, (112, 112), interpolation=cv2.INTER_LINEAR) for x in imgs for v in x]
        ).reshape(len(imgs), 11, 112, 112, 3)
        features = np.stack([src.extract(x, pairs) for x in rgb])
        sums = rgb[:, :5].reshape(len(imgs), 5, 7, 16, 7, 16, 3).sum((3, 5), dtype=np.uint16)
        assert not cache.exists()
        np.savez_compressed(cache, flow=features, sums=sums)
        save_json(
            dest,
            dict(
                cv2=cv2.__version__,
                parent=file_digest(source),
                sha=file_digest(cache),
                code=file_digest(Path(__file__)),
                reader=file_digest(Path(src.__file__)),
            ),
        )
        print(view, len(imgs), flush=True)


if __name__ == "__main__":
    run()
