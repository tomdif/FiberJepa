"""Replay matched archived controls twice on each runtime. Inspect how
the live image at the same time differs from the archived observation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_foundation_eval as frozen
from .omni_v12_cache import file_digest, save_json


def run(root, name):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    frozen.BASE = root
    frozen.SOURCE = root / "results/multimodal/omni_v12/foundation"
    dst = Path("results/multimodal/omni_v12/rgb_drift")
    dst.mkdir(exist_ok=True, parents=True)
    seen = {}
    for t in frozen.TASKS:
        f = root / f"results/multimodal/omni_v5/joint/fiber_v5_omni/{t}_omni_cem.json"
        records = json.loads(f.read_text())["records"][:8]
        db = frozen.Packed(t, "joint")
        samples = []
        for _ in range(2):
            env = evaluate.make_env(t)
            batch = []
            try:
                for i, d in enumerate(records):
                    assert d["row"] == db.fields["row"][i]
                    db.configure(env, i, i)
                    x = env.render().copy()
                    for a in d["actions"][:4]:
                        env.step(np.asarray(a, dtype=np.float64))
                    batch.append(np.stack([x, env.render().copy()]))
            finally:
                evaluate.close_env(env)
            samples.append(np.stack(batch))
        y = np.stack(samples)
        assert y.shape == (2, 8, 2, 224, 224, 3) and y.dtype == np.uint8
        target = dst / f"{name}_{t}.npz"
        assert not target.exists()
        np.savez_compressed(target, frames=y)
        seen[t] = dict(input=file_digest(f), out=file_digest(target))
        print(
            t,
            "at reset",
            abs(y[0, :, 0].astype(int) - db.images[:8]).mean(),
            "repeat",
            abs(y[0].astype(int) - y[1]).mean(),
            flush=True,
        )
    save_json(dst / f"{name}.json", dict(source=file_digest(Path(__file__)), inputs=seen, device=name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", choices=["a100", "rtx"], required=True)
    run(**vars(p.parse_args()))
