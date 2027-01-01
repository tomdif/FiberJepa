"""Evaluate Spectrum-JEPA on the exact COCO 80-class object probe (memory, key, and scene slots)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import spectrum

from . import object_probe as op
from . import spoken, spoken_data, spoken_eval, train


@torch.inference_mode()
def encode_features(model, ds, sensor: str, rows: np.ndarray, batch: int = 256):
    inv = None
    if sensor != "audio":
        indices = ds.phrase if sensor == "text" else ds.owner
        first, inv = spoken_eval.first_index(indices[rows])
        rows = rows[first]
    out = {"memory": [], "key": [], "scene": []}
    device = next(model.parameters()).device
    for i in range(0, len(rows), batch):
        values = ds.signal(sensor, rows[i : i + batch], device)
        mem, fine = spectrum.observe_scene(model, {sensor: values})
        out["memory"].append(mem.slots.mean(1).cpu().numpy())
        out["key"].append(model.encoder.embed(mem).cpu().numpy())
        sc = model.spectrum.key(mem, fine_rgb=fine).flatten(1).cpu().numpy()
        out["scene"].append(sc)
    codes = {k: np.concatenate(v) for k, v in out.items()}
    return codes if inv is None else {k: v[inv] for k, v in codes.items()}


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = spoken.load("train", a.spoken)
    gallery = spoken.load(a.split, a.spoken)
    train_rows = op.support(src.owner)
    obj, _, _ = op.targets(a.annotations, [src, gallery])
    y_train = obj["train"][src.owner[train_rows]]
    y_eval = obj[a.split]

    bundle = spectrum.load(a.model, device=device)
    model = bundle.model
    eval_rows = np.arange(len(gallery.owner))
    img_first, _ = spoken_eval.first_index(gallery.owner)

    results = {}
    for sensor in spoken.MODALITIES:
        tr = encode_features(model, src, sensor, train_rows, batch=a.batch)
        if sensor == "rgb":
            ev = encode_features(model, gallery, sensor, img_first, batch=a.batch)
            y_e = y_eval
        else:
            ev = encode_features(model, gallery, sensor, eval_rows, batch=a.batch)
            y_e = y_eval[gallery.owner]
        for pt in ("memory", "key", "scene"):
            scores = op.fit(tr[pt], y_train, ev[pt])
            _, y_s, end = op.ranked(scores, y_e)
            ap = op.average_precision(y_s, end)
            results[f"{sensor}_{pt}_mAP"] = round(100.0 * float(ap.mean()), 2)

    out = a.out or (Path("results/multimodal/spectrum") / f"{a.model.stem}_objects_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(model=a.model.stem, split=a.split, scores=results)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(a.model.stem, a.split, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "val"), default="val")
    p.add_argument("--spoken", type=Path, default=spoken_data.ROOT)
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("sources/spoken/annotations_trainval2014.zip"),
    )
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
