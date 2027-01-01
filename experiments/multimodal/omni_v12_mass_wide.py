"""Apply all six frozen predictors to 25 separate panels, including BridgeData."""

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_mass_views as old
from . import omni_v12_sequence_eval as seq
from .omni_v12_cache import file_digest, save_json

ref = old.ref
read = old.read
source = old.source
OUT = old.OUT.parent / "mass_wide"


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    cv2.setNumThreads(1)
    models, weights = old.load()
    sources = seq.files()
    parent = seq.OUT / "plan.json"
    assert read(parent)["groups"] == list(sources)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        source=file_digest(Path(source.__file__)),
        parent=file_digest(parent),
        loader=file_digest(Path(seq.__file__)),
        test=file_digest(Path(old.__file__)),
        views=file_digest(old.OUT / "plan.json"),
        weights=weights,
        groups=list(sources),
        criterion="All 25 other panels. Keep trained motion predictors, target, history, model averaging and controls unchanged. Primary transfer is the 101 paired WidowX recordings with whole sessions kept together and both views. Also report the extra 96 primary-only episodes, and all other panels separately to identify declines. Eight commands with history is primary. No control claims. Other models have been tested on these episodes.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    for name, info in sources.items():
        f = OUT / (name + ".json")
        if f.exists():
            assert read(f)["plan"] == lk
            continue
        tic = time.monotonic()
        x, _, ids, hashes = seq.get(*info)
        sequence = seq.OUT / (name + ".json")
        z = read(sequence)
        assert z["plan"] == spec["parent"] and z["group"] == name
        assert [r["id"] for r in z["rows"]] == ids and [r["images"] for r in z["rows"]] == hashes
        rows = []
        obs = []
        for i in range(0, len(x), 24):
            batch = np.stack([ref.method.resize(y) for y in x[i : i + 24]])
            for j, r in enumerate(batch):
                images = seq.f.sha(
                    np.stack([cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) for y in x[i + j]])
                )
                assert images == hashes[i + j]
                rows.append(dict(id=ids[i + j], images=images, **source.fields(r)))
            now = torch.from_numpy(batch[:, 4].copy()).cuda()
            earlier = torch.from_numpy(batch[:, 2].copy()).cuda()
            cur = now.repeat(2, 1, 1, 1)
            past = torch.cat([earlier, now], 0)
            valid = cur.new_ones((len(cur), 1), dtype=torch.float32)
            valid[len(now) :] = 0
            v = torch.stack([net(cur, past, valid) for net in models.values()], 1)
            assert torch.isfinite(v).all() and torch.allclose(
                v.sum(-1), torch.ones_like(v[:, :, 0]), atol=1.0e-5, rtol=0.0
            )
            obs.append(torch.stack(v.chunk(2, dim=0), dim=1).cpu())
        pred = torch.cat(obs).contiguous().numpy().astype("<f4")
        assert pred.shape == (len(x), 2, 6, 256)
        save_json(
            f,
            dict(
                name=name,
                plan=lk,
                ref=file_digest(sequence),
                rows=rows,
                shape=pred.shape,
                pred=base64.b64encode(pred.tobytes()).decode("ascii"),
                seconds=time.monotonic() - tic,
            ),
        )
        print(name, len(x), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
