"""External robot transfer with the frozen nine-source and seven-source models."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_nine_eval as nine
from .omni_v12_cache import file_digest, save_json

method = nine.stamp
f = nine.f
OUT = nine.OUT.parent / "widow_eval"
DATA = OUT.parent / "widow_data"


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    net, ssl = nine.held.get.load()
    seven, before = nine.prior.load()
    current, weights = nine.load()
    heads = {}
    for prefix, models in [("seven", seven), ("nine", current)]:
        for name, m in models.items():
            kind, s = name.split("_")
            heads[f"{kind}_{prefix}_{s}"] = m
    plan = nine.OUT / "plan.json"
    base = f.read(plan)
    assert (
        base["code"] == file_digest(Path(nine.__file__))
        and base["weights"] == weights
        and base["baseline"] == before
    )
    assert base["reader"] == file_digest(Path(method.__file__))
    parent = DATA / "plan.json"
    clips = f.read(parent)
    assert f.read(DATA / "decode.json")["plan"] == file_digest(parent)
    sources = {}
    for name in ("primary", "wrist"):
        doc = DATA / (name + ".json")
        meta = f.read(doc)
        raw = Path(f"scratch/v12_widow/{name}.npz")
        assert file_digest(raw) == meta["sha"] and meta["plan"] == file_digest(parent)
        sources[name] = file_digest(doc)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(parent),
        nine=file_digest(plan),
        sources=sources,
        inputs=file_digest(DATA / "decode.json"),
        model=base["model"],
        seed=method.SEED,
        criterion="Zero additional training. Primary outcome is matched nine-source relative selection versus v10 on 101 paired recordings. Episodes remain paired between simultaneous cameras and session groups are resampled intact. Report by view and across 96 separate primary recordings. Also test seven sources, forecast only, no previous decision rule, opposite signs and copying. No exclusion for missing image content in primary result. Check complete imagery separately. Finish all recordings before scoring.",
    )
    if path.exists():
        assert f.read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for name in sources:
        dest = OUT / (name + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        with np.load(Path(f"scratch/v12_widow/{name}.npz"), allow_pickle=False) as src:
            x = src["rgb"]
            u = src["commands"]
            assert src["episode"].tolist() == clips["ids"][: len(x)]
        assert x.shape == (len(u), 11, 224, 224, 3) and u.shape == (len(x), 10, 4, 7) and np.isfinite(u).all()
        rows = []
        for i, img in enumerate(x):
            res = method.measure(net, ssl, heads, img, u[i], i)
            rows.append(dict(i=i, episode=clips["ids"][i], images=f.sha(img), commands=f.sha(u[i]), **res))
        save_json(dest, dict(name=name, plan=lock, rows=rows, seconds=time.monotonic() - tic))
        print(name, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
