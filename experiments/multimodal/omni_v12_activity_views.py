"""Measure transfer of the frozen early motion density across recorded cameras.

The predictor sees the current RGB alone. Other images only provide measurements.
Record patch energy as integer sums for an independent scoring pass.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_retrace_policy as training
from . import omni_v12_triview_eval as ref
from .omni_v12_cache import file_digest, save_json

OUT = ref.OUT.parent / "activity_views"
read = ref.read


def tile(d):
    assert d.shape == (112, 112, 3)
    return d.reshape(16, 7, 16, 7, 3).sum((1, 3, 4), dtype=np.int64).flatten().tolist()


def fields(x):
    assert x.shape == (11, 112, 112, 3) and x.dtype == np.uint8
    y = x[4].astype(np.int32)

    def diff(i):
        return tile((x[i] - y) ** 2)

    a = np.diff(y, axis=0, append=y[-1:]) ** 2
    b = np.diff(y, axis=1, append=y[:, -1:]) ** 2
    return dict(edges=tile(a + b), past=diff(2), future=diff(6), later=diff(10))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    cv2.setNumThreads(1)
    models, ids = training.load()
    sources = ref.sources()
    assert read(ref.OUT / "plan.json")["registry"] == sources
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                triview_eval=ref,
                chord_direct=ref.method,
                retrace_policy=training,
                retrace_fit=training.training,
                retrace_model=training.training.model,
            ).items()
        },
        views=file_digest(ref.OUT / "plan.json"),
        training=file_digest(training.training.OUT / "plan.json"),
        seeds=training.SEEDS,
        weights=ids,
        registry=sources,
        criterion="Same image streams as the three-view study. Input is frame 4 alone at 112 pixels. Forecast spatial density of change at 8 commands from single-frame sensitivity trained in the four simulators. Compare mean cross entropy per demonstration against the mean over wrong images within each panel, uniform, shifted by 8 rows, current-image squared gradients, and the preceding 8 commands of visible change. Add 5% uniform to every density to equalize support. Primary test average over fits and matched views then recordings, comparing correct images to mismatched images. Also show 24-command change and mass in the top 16 patches. No scene ID, command, past frame or future frame as input to any model. No inference of causation from recorded footage. No control success claim.",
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
        x, u = ref.get(name, info)
        n = len(x)
        assert x.shape[:2] == (len(info["ids"]), 11)
        base = read(ref.OUT / (name + ".json"))
        assert base["plan"] == spec["views"]
        rows = []
        for i in range(0, n, 24):
            b = np.stack([ref.method.resize(y) for y in x[i : i + 24]])
            z = torch.from_numpy(b[:, 4].copy()).to("cuda")
            forecasts = {
                str(seed): net(z)[:, 1].float().flatten(1).cpu().numpy() for seed, net in models.items()
            }
            for j, example in enumerate(b):
                index = i + j
                old = base["rows"][index]
                sha = ref.more.held.f.sha(example)
                assert sha == old["img"] and old["id"] == info["ids"][index]
                pred = {k: v[j].tolist() for k, v in forecasts.items()}
                rows.append(dict(id=old["id"], i=index, img=sha, pred=pred, **fields(example)))
        save_json(f, dict(plan=lk, name=name, rows=rows, seconds=time.monotonic() - tic))
        print(name, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
