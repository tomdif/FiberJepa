"""Re-decode the same reserved RGB to test a real break in a single stream."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from . import omni_v12_cut_fields as src
from .omni_v12_cache import file_digest, save_json

OUT = src.META.parent / "cut_boundary"
CACHE = Path("scratch/v12_cut_boundary")


def read(p):
    return json.loads(p.read_text())


def run():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    parent = src.META / "plan.json"
    p = read(parent)
    meta = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(parent),
        reader=file_digest(Path(src.__file__)),
        criterion="Use the same reserved DROID recordings, unchanged model, cutoff and commands for a secondary hard-cut test. Use previous camera images zero to three and current camera image four onwards with no perspective overlap. Compare all six ordered directions, previous full overlapping controls, and the simple rule clearing the cross-camera feature alone. No extra episodes or fitting.",
    )
    plan = OUT / "plan.json"
    if plan.exists():
        assert read(plan) == meta
    else:
        save_json(plan, meta)
    for i, c in enumerate(p["cohorts"]):
        report = OUT / f"pack_{i}.json"
        cache = CACHE / f"pack_{i}.npz"
        if report.exists():
            assert read(report)["plan"] == file_digest(plan) and read(report)["sha"] == file_digest(cache)
            continue
        images = []
        ids = None
        proof = []
        for view, video in zip(["exterior", "other", "wrist"], c["files"][1:], strict=True):
            f = src.META / f"batch{i}_{view}.json"
            r = read(f)
            assert r["plan"] == file_digest(parent) and r["code"] == meta["reader"]
            path = src.hub.fetch(src.hub.FULL, video)
            assert file_digest(path) == r["video"]
            if ids is None:
                ids = r["ids"]
            assert r["ids"] == ids
            x, info = src.decode(path, r["starts"])
            assert info == r["info"]
            rgb = np.stack(
                [cv2.resize(frame, (112, 112), interpolation=cv2.INTER_LINEAR) for row in x for frame in row]
            ).reshape(len(ids), 11, 112, 112, 3)
            assert [hashlib.sha256(t.tobytes()).hexdigest() for t in rgb] == r["hashes"]
            images.append(np.stack([[cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in row[3:5]] for row in rgb]))
            proof.append(file_digest(f))
            print(i, view, len(ids), flush=True)
        z = np.stack(
            [
                np.stack(
                    [
                        np.stack([src.field(frame[0], obs[1]) for frame, obs in zip(past, cur)])
                        for past in images
                    ]
                )
                for cur in images
            ]
        )
        assert z.shape == (3, 3, len(ids), 7, 7, 8) and np.isfinite(z).all() and not cache.exists()
        tmp = cache.with_suffix(".part.npz")
        np.savez_compressed(tmp, flow=z, episode=ids)
        tmp.rename(cache)
        save_json(report, dict(plan=file_digest(plan), sha=file_digest(cache), inputs=proof, n=len(ids)))


if __name__ == "__main__":
    run()
