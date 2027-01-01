"""Sensitivity of a single OMNI planning decision to reset and render noise.
The world model sees the two recorded images separately, with common
random numbers and empty search history each time. No command is sent.
"""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_foundation_eval as base
from .omni_v12_cache import file_digest, save_json


def inputs(task, hardware):
    root = Path("results/multimodal/omni_v12/rgb_drift")
    if hardware == "a100":
        root = base.BASE / root
    src = root / f"{hardware}_{task}.npz"
    spec = base.read(root / f"{hardware}.json")
    assert spec["inputs"][task]["out"] == file_digest(src)
    with np.load(src) as z:
        return z["frames"][0, :, 1], file_digest(src)


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.13)
    base.seed(8435)
    model = base.omni_v6.load(base.MODEL, sha256=base.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    root = base.OUT.parent / "fragility"
    root.mkdir(exist_ok=True, parents=True)
    for t in base.TASKS:
        f = root / (t + ".json")
        if f.exists():
            continue
        rows = []
        db = base.Packed(t, "joint")
        x, a = inputs(t, "a100")
        y, b = inputs(t, "rtx")
        for i in range(8):
            goal = db.images[256 + i : 257 + i]

            def trial(start, seed):
                base.seed(seed)
                net = base.actor.OmniTransfer(
                    model, variant="reference", k_samples=144, flow_samples=48, cem_rounds=3
                )
                return net.plan(start[None].copy(), goal, db.axes)[0].tolist()

            seed = 17119991 + 100 * i + 4
            one = trial(x[i], seed)
            two = trial(y[i], seed)
            duplicate = trial(x[i], seed)
            new_seed = trial(x[i], seed + 20673)
            rows.append(
                dict(
                    i=i,
                    x=base.sha(x[i]),
                    y=base.sha(y[i]),
                    a=one,
                    b=two,
                    duplicate=duplicate,
                    new_seed=new_seed,
                )
            )
        save_json(
            f,
            dict(
                code=file_digest(Path(__file__)),
                actor=file_digest(Path(base.actor.__file__)),
                model=base.WEIGHT,
                a100=a,
                rtx=b,
                rows=rows,
            ),
        )
        print(
            t,
            "images",
            sum(v["x"] != v["y"] for v in rows),
            "actions",
            sum(v["a"] != v["b"] for v in rows),
            "repeat",
            sum(v["a"] != v["duplicate"] for v in rows),
            flush=True,
        )


if __name__ == "__main__":
    run()
