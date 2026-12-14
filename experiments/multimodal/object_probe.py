"""Independent frozen probes for photos, spoken captions and writing.

Data stays local. The ledger retains ranked hit masks and tie boundaries.
Photo memory scores also retain anonymous rank permutations for paired draws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import geometry

from . import audit, spoken, spoken_data, spoken_eval, tables, train
from .download import digest
from .robot_data import ensure, store

DEST = audit.ROOT / "objects"
SUPPORT = 16384
POINTS = ("memory", "key")
SENSORS = spoken.MODALITIES
SEED = 313018
PRIMARY = "rgb_memory"


def identity(name, part):
    if name == "shared12_s0" and part == "dev":
        record = audit.record(audit.PAPER.parent / "artifacts/multimodal-twelve.json")
        return record["files"]["models/multimodal/shared12_s0.pt"]["sha256"]
    if name.startswith("omit_"):
        return audit.record(audit.PAPER / "frozen/teaching.json")[name]["model"]
    return tables.identity(name)


def support(owner, n=SUPPORT):
    """One recording per photo, identical across systems and modalities."""
    ids, first, count = np.unique(owner, return_index=True, return_counts=True)
    ensure(
        len(owner) > 0
        and np.all(owner[1:] >= owner[:-1])
        and np.array_equal(ids, np.arange(len(ids))),
        "Photo order",
    )
    ensure(0 < n <= len(ids), "Support size")
    rng = np.random.default_rng(SEED)
    images = rng.choice(len(ids), n, replace=False)
    return first[images] + rng.integers(count[images])


def targets(archive, sets):
    """COCO annotations are not aligned with SpokenCOCO by row or split."""
    pin = audit.record(spoken_data.PIN)[spoken_data.ANNOTATIONS]["sha256"]
    ensure(digest(archive) == pin, "Annotations changed")
    classes = None
    found = {}
    with zipfile.ZipFile(archive) as f:
        for part in ("val", "train"):
            raw = json.loads(f.read("annotations/instances_" + part + "2014.json"))
            category = sorted(t["id"] for t in raw["categories"])
            ensure(
                len(set(category)) == len(category) == 80
                and (classes is None or category == classes),
                "Category IDs",
            )
            classes = category
            col = {key: i for i, key in enumerate(classes)}
            current = {x["id"]: np.zeros(80, bool) for x in raw["images"]}
            ensure(
                len(current) == len(raw["images"]) and found.keys().isdisjoint(current),
                "Photo collision",
            )
            for row in raw["annotations"]:
                current[row["image_id"]][col[row["category_id"]]] = True
            found.update(current)
            del raw
    result = {}
    seen = set()
    for ds in sets:
        with np.load(spoken_data.ROOT / ds.split / "links.npz", allow_pickle=False) as f:
            images = f["image"]
        ensure(
            len(images) == len(ds.rgb) == len(set(images)) and seen.isdisjoint(images),
            "Gallery overlap",
        )
        seen.update(images)
        y = np.stack([found[i] for i in images])
        ensure(y.shape == (len(images), 80), "Label shape")
        result[ds.split] = y
    return result, classes, pin


def fit(x, y, z):
    """Center on the support set only. Regress each class without a tuned threshold."""
    ensure(
        x.ndim == y.ndim == z.ndim == 2 and len(x) == len(y) > 0 and x.shape[1] == z.shape[1],
        "Feature shape",
    )
    ensure(np.isfinite(x).all() and np.isfinite(z).all() and y.dtype == np.bool_, "Probe inputs")
    a = x.astype(np.float64)
    mean = a.mean(0)
    scale = a.std(0).clip(min=1e-6)
    a = (a - mean) / scale
    prior = y.mean(0)
    w = np.linalg.solve(a.T @ a + 0.01 * len(a) * np.eye(a.shape[1]), a.T @ (y - prior))
    scores = ((z - mean) / scale) @ w + prior
    ensure(np.isfinite(scores).all(), "Nonfinite scores")
    return scores


def ranked(scores, labels):
    """Classes by examples, sorted by decreasing score. Preserve exact ties."""
    ensure(
        scores.shape == labels.shape
        and scores.ndim == 2
        and len(scores) > 0
        and np.isfinite(scores).all()
        and labels.dtype == np.bool_,
        "Invalid score matrix",
    )
    order = np.argsort(-scores.T, axis=1, kind="stable")
    y = np.take_along_axis(labels.T, order, axis=1)
    s = np.take_along_axis(scores.T, order, axis=1)
    end = np.ones_like(y)
    end[:, :-1] = s[:, :-1] != s[:, 1:]
    return order, y, end


def average_precision(y, end, counts=None):
    """Threshold-grouped binary AP per class. Multiplicities follow sorted examples."""
    ensure(
        y.dtype == end.dtype == np.bool_
        and y.ndim == 2
        and y.shape == end.shape
        and end[:, -1].all(),
        "Rank layout",
    )
    if counts is None:
        weights = np.ones_like(y, dtype=np.int64)
    else:
        ensure(
            counts.shape == y.shape and counts.dtype.kind in "ui" and (counts >= 0).all(),
            "Multiplicity",
        )
        weights = counts
    result = []
    for hits, last, mult in zip(y, end, weights, strict=True):
        total = np.cumsum(mult)[last]
        pos = np.cumsum(hits * mult)[last]
        increments = np.diff(pos, prepend=np.int64(0))
        result.append(float((increments * (pos / np.maximum(total, 1))).sum() / max(1, pos[-1])))
    return np.asarray(result)


def encoded(model, ds, sensor, rows, batch):
    """Read each distinct normalized text and photograph once per partition."""
    inv = None
    if sensor != "audio":
        indices = ds.phrase if sensor == "text" else ds.owner
        first, inv = spoken_eval.first_index(indices[rows])
        rows = rows[first]
    out = {point: [] for point in POINTS}
    device = next(model.parameters()).device
    for i in range(0, len(rows), batch):
        values = ds.signal(sensor, rows[i : i + batch], device)
        mem = model.observe({sensor: values})
        out["memory"].append(mem.slots.mean(1).cpu().numpy())
        out["key"].append(model.encoder.embed(mem).cpu().numpy())
    codes = {k: np.concatenate(v) for k, v in out.items()}
    return codes if inv is None else {k: v[inv] for k, v in codes.items()}


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@torch.inference_mode()
def run(a):
    ensure(a.batch > 0, "Batch size")
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = spoken.load("train")
    gallery = spoken.load(a.part)
    train_rows = support(src.owner)
    obj, classes, pin = targets(a.annotations, [src, gallery])
    y = obj["train"][src.owner[train_rows]]
    info = dict(
        split=a.part,
        annotations=pin,
        index=digest(spoken_data.INDEX),
        support=fingerprint(train_rows.astype("<i8")),
        support_labels=fingerprint(y),
        evaluation_labels=fingerprint(obj[a.part]),
        categories=classes,
        train_positive=y.sum(0).tolist(),
        script=digest(Path(__file__)),
        geometry=digest(Path(geometry.__file__)),
        batch=a.batch,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    for path in a.paths:
        name = path.stem
        file = DEST / a.part / (name + ".npz")
        ensure(
            not file.exists() and not file.with_suffix(".json").exists(),
            "Refusing to overwrite a result",
        )
        pack = load_checkpoint(path, device=device, sha256=identity(name, a.part))
        records = {}
        logs = {}
        for sensor in SENSORS:
            if sensor == "rgb":
                rows = spoken_eval.first_index(gallery.owner)[0]
            else:
                rows = np.arange(len(gallery.owner))
            target = obj[a.part][gallery.owner[rows]]
            a0 = encoded(pack.model, src, sensor, train_rows, a.batch)
            a1 = encoded(pack.model, gallery, sensor, rows, a.batch)
            for point in POINTS:
                key = sensor + "_" + point
                s = fit(a0[point], y, a1[point])
                order, true, last = ranked(s, target)
                ap = average_precision(true, last)
                records[key] = np.packbits(np.stack([true, last]), axis=-1)
                if key == PRIMARY:
                    ensure(len(s) < 65536, "Unexpected image count")
                    records["order"] = order.astype(np.uint16)
                geo = geometry.Moments().update(torch.from_numpy(a1[point])).report()
                logs[key] = dict(rows=len(target), ap=ap.tolist(), geometry=asdict(geo))
                print(
                    name,
                    key,
                    "AP",
                    round(100 * ap.mean(), 3),
                    "rank",
                    round(geo.effective_rank, 2),
                    "fraction",
                    round(geo.variance_fraction, 4),
                    flush=True,
                )
        store(file, **records)
        data = dict(
            info,
            name=name,
            model=pack.info["sha256"],
            count=pack.info["count"],
            ledger=digest(file),
            results=logs,
        )
        with file.with_suffix(".json").open("x") as f:
            f.write(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--part", choices=("dev", "val"), default="dev")
    p.add_argument("--annotations", type=Path, default=spoken_data.SOURCE / spoken_data.ANNOTATIONS)
    run(p.parse_args())
