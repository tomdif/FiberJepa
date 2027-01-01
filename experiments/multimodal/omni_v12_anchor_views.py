"""Prepare the previously separate camera panel for a new, frozen, within-window test."""

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import omni_v12_optic_blocks as feat
from . import omni_v12_triview_eval as ref
from .omni_v12_cache import file_digest, save_json

OUT = ref.OUT.parent / "anchor_views"
CACHE = Path("scratch/v12_anchor_views")


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    parent = ref.OUT / "plan.json"
    p = ref.read(parent)
    groups = ref.sources()
    assert p["registry"] == groups and file_digest(Path(ref.__file__)) == p["code"]
    spec = dict(
        parent=file_digest(parent),
        source=p["code"],
        commands=10,
        width=112,
        pairs=[list(v) for v in feat.TESTS],
        features=file_digest(Path(feat.__file__)),
        cv2=cv2.__version__,
        code=file_digest(Path(__file__)),
        criterion="Test the three frozen relative-motion and coordinate fits on all separate camera panels. Six-way top one on ordinary data. Primary camera endpoint is the per-recording mean of all three DROID cameras. Check simultaneous control remap and feature rotation, wrong anchor order, and changes of camera between support and targets on all synchronized multi-view sets. No task or camera ID or hardware interaction.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert ref.read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    with patch.multiple(feat, ROOT=OUT, CACHE=CACHE):
        for key, reg in groups.items():
            x, u = ref.get(key, reg)
            n = len(x)
            d = u.shape[-1]
            assert x.shape[:2] == (n, 11) and u.shape == (n, 10, 4, d) and d <= 8 and np.isfinite(u).all()
            record = ref.OUT / (key + ".json")
            raw = ref.read(record)
            assert raw["plan"] == spec["parent"]
            assert [r["id"] for r in raw["rows"]] == reg["ids"]
            assert [r["raw"] for r in raw["rows"]] == u[:, 3:6].tolist()
            assert [r["img"] for r in raw["rows"]] == [
                ref.more.held.f.sha(ref.method.resize(row)) for row in x
            ]
            rgb = np.stack(
                [[cv2.resize(v, (112, 112), interpolation=cv2.INTER_LINEAR) for v in row] for row in x]
            )
            mask = np.zeros((n, 8), np.float32)
            mask[:, :d] = 1
            cmd = np.pad(np.clip(u, -1, 1).astype(np.float32), ((0, 0), (0, 0), (0, 0), (0, 8 - d)))
            feat.write(key, lk, rgb, cmd, mask, feat.TESTS, file_digest(record))


if __name__ == "__main__":
    run()
