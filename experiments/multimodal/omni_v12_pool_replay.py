"""Full replay check of camera input hashes, images, commands and target vectors."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_cache as pool
from . import omni_v12_predecessor_inputs as cache
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    cv2.setNumThreads(1)
    f.seed(8435)
    net, ssl = get.load()
    plan = pool.OUT / "plan.json"
    cfg = f.read(plan)
    assert cfg["model"] == get.WEIGHT and cfg["code"] == file_digest(Path(pool.__file__))
    result = {}
    for t in cfg["domains"]:
        src = pool.ROOT / f"scratch/v12_motion_train_inputs/{t}.npz"
        meta = f.read(pool.check(t))
        assert file_digest(pool.check(t)) == cfg["files"][t]
        assert file_digest(src) == meta["sha"]
        prior = pool.OUT / (t + ".json")
        rows = f.read(prior)["rows"]
        start = time.monotonic()
        delta = {}
        with np.load(src, allow_pickle=False) as data:
            images = data["rgb"]
            commands = data["commands"]
            assert data["episode"].tolist() == meta["ids"] and data["offset"].tolist() == meta["starts"]
        for x, u, row in zip(images, commands, rows, strict=True):
            assert row["images"] == f.sha(x) and row["actions"] == u.tolist()
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(x))[1]).float()
            features = pool.descriptor.descriptor(z)
            features["optical"] = pool.optic.optic(x)
            assert features.keys() == row["features"].keys()
            for k, v in features.items():
                ref = torch.tensor(row["features"][k])
                d = float((ref - v.cpu()).abs().max())
                assert torch.isfinite(v).all() and np.isfinite(d)
                delta[k] = max(d, delta.get(k, 0.0))
        result[t] = dict(
            count=len(rows),
            sha=meta["sha"],
            parent=file_digest(prior),
            maximum=delta,
            seconds=time.monotonic() - start,
        )
        print(t, len(rows), delta, flush=True)
    out = cache.OUT / "input_check.json"
    assert not out.exists()
    save_json(
        out,
        dict(source=file_digest(Path(__file__)), plan=file_digest(plan), model=get.WEIGHT, results=result),
    )
    assert all(max(d["maximum"].values()) == 0 for d in result.values())


if __name__ == "__main__":
    run()
