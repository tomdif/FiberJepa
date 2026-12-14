"""Evaluate a frozen predictor on the complete Flickr8k test gallery without adaptation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, continual_lock, flickr_data, spoken_eval, spoken_report, train
from .download import digest
from .robot_data import ensure, store

BATCH = 256
BLOCK = 512
DEST = audit.ROOT / "flickr"


def protocol():
    ensure(continual_lock.EVALUATOR == digest(Path(spoken_eval.__file__)), "Different evaluator")
    return dict(
        source=digest(flickr_data.INDEX),
        split="test",
        batch=BATCH,
        block=BLOCK,
        ks=list(spoken_eval.K),
        evaluator=continual_lock.EVALUATOR,
        code=digest(Path(__file__)),
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds, speaker = flickr_data.load(a.root)
    spec = protocol()
    for path in a.models:
        pack = load_checkpoint(path, device=device)
        d = spoken_eval.evaluate(pack.model, ds, device, BATCH, BLOCK)
        metrics = spoken_eval.report(d)
        spoken_report.grouping(d, audit.record(flickr_data.INDEX))
        for key, x, y in spoken_report.TASKS:
            spoken_report.possible(d, key, x, y)
        # Preserve the grouping without retaining any original speaker identifiers.
        _, group = np.unique(speaker, return_inverse=True)
        target = a.out / (path.stem + ".npz")
        store(target, **d, speaker=group.astype(np.int32))
        obj = dict(model=pack.info["sha256"], sha256=digest(target), **spec, metrics=metrics)
        header = target.with_suffix(".json")
        if header.exists():
            ensure(audit.record(header) == obj, "Existing evaluation differs")
        else:
            header.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
        print(
            path.stem,
            {
                k: round(100 * v["recall"][0], 3)
                for k, v in metrics.items()
                if k.startswith(("predict", "both"))
            },
            flush=True,
        )
        del pack


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--root", type=Path, default=flickr_data.ROOT)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
