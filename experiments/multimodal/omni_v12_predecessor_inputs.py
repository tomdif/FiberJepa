"""Re-encode the exact pooled training windows into frozen, full spatial JEPA latents.

Only training episodes enter these shards. Feature extraction never opens an
evaluation recording. Clip digests and the underlying replay hashes must match.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_cache as pool
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = pool.OUT.parent / "predecessor_inputs"
ROOT = Path("scratch/v12_predecessor")


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    f.seed(8435)
    net, ssl = get.load()
    OUT.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    parent = pool.OUT / "plan.json"
    prior = f.read(parent)
    assert prior["model"] == get.WEIGHT and prior["code"] == file_digest(Path(pool.__file__))
    spec = dict(
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        parent=file_digest(parent),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(motion_cache=pool, foundation_eval=f, recourse_eval=get).items()
        },
        domains=pool.DOMAINS,
        clips={t: file_digest(pool.OUT / (t + ".json")) for t in pool.DOMAINS},
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for t in pool.DOMAINS:
        start = time.monotonic()
        target = ROOT / f"{t}.npy"
        report = OUT / f"{t}.json"
        if report.exists():
            meta = f.read(report)
            assert meta["plan"] == lock and meta["sha"] == file_digest(target)
            continue
        assert not target.exists()
        cfg = f.read(pool.check(t))
        assert prior["files"][t] == file_digest(pool.check(t))
        rows = f.read(pool.OUT / (t + ".json"))["rows"]
        assert [x["episode"] for x in rows] == cfg["ids"]
        if t in f.TASKS:
            ids = f.read(get.BASE.with_suffix(".train_split.json"))[t]["train_episodes"]
            assert set(cfg["ids"]) <= set(ids)
        else:
            assert max(cfg["ids"]) < 68
        src = pool.ROOT / f"scratch/v12_motion_train_inputs/{t}.npz"
        assert file_digest(src) == cfg["sha"]
        with np.load(src, allow_pickle=False) as tmp:
            assert tmp["episode"].tolist() == cfg["ids"] and tmp["offset"].tolist() == cfg["starts"]
            frames = tmp["rgb"]
        assert len(rows) == len(frames)
        codes = []
        for row, x in zip(rows, frames, strict=True):
            assert f.sha(x) == row["images"]
            raw = ssl.encode_rgb_world(torch.from_numpy(x))[1]
            z = net.vision_disreg.encode_patches(raw).half()
            assert z.shape == (11, 256, 256) and z.isfinite().all()
            codes.append(z.cpu().numpy())
        tmp = ROOT / f"{t}.partial.npy"
        np.save(tmp, np.stack(codes), allow_pickle=False)
        tmp.rename(target)
        save_json(
            report,
            dict(plan=lock, sha=file_digest(target), frames=len(rows) * 11, seconds=time.monotonic() - start),
        )
        print(t, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
