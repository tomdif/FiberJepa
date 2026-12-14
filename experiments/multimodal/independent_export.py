"""Verify isolated encoder fits and compute private scene representations for alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import flickr_data, spoken, spoken_keys, train
from . import independent_fit as fit
from .download import digest
from .robot_data import ensure, store

LOCK = Path("benchmarks/multimodal/frozen/independent.json")
CACHE = Path("scratch/independent")
PARTS = ("dev", "val", "flickr")
SIZES = {"dev": 1024, "val": 5000, "flickr": 1000}
BATCH = 256


def load(mode, seed):
    key = f"{mode}_{seed}"
    path = fit.MODELS / (key + ".pt")
    record = fit.ROOT / "train" / (key + ".json")
    spec = fit.settings(mode, seed)
    info = json.loads(record.read_text())
    ensure(spec == info["spec"] and info["model"] == digest(path), "Unexpected checkpoint")
    data = torch.load(path, map_location="cpu", weights_only=True)
    ensure(spec == data["spec"], "Incorrect encoder settings")
    model = fit.Encoder(fit.CFG)
    model.load_state_dict(data["weights"], strict=True)
    ensure(
        info["parameters"] == sum(p.numel() for p in model.parameters())
        and all(torch.isfinite(p).all() for p in model.parameters()),
        "Invalid model",
    )
    trace = info["trace"]
    ensure(
        [r["step"] for r in trace] == [1, *range(256, fit.STEPS + 1, 256)]
        and info["precision"] == "bf16"
        and info["photos"] == 117263
        and 0 < info["active_parameters"] < info["parameters"],
        "Incomplete fit",
    )
    src = json.loads(spoken.data.INDEX.read_text())["splits"]["train"]
    ensure(
        info["observations"] == src["images" if mode == "rgb" else "recordings"],
        "Wrong training data",
    )
    for row in trace:
        ensure(
            abs(row["rate"] - train.schedule(row["step"] - 1, fit.STEPS, fit.PEAK)) <= 1e-18
            and len(row["metrics"]) == 5
            and np.isfinite([*row["metrics"], row["peak"]]).all()
            and abs(row["metrics"][0] - np.dot(row["metrics"][1:4], [1, 1, 2])) < 1e-5,
            "Corrupt trace",
        )
    return model.eval(), info


def verify(write=False):
    shared = {}
    batches = {}
    initial = {}
    for seed in fit.SEEDS:
        for mode, s in fit.KINDS.items():
            key = f"{mode}_{seed}"
            _, m = load(mode, seed)
            tag = (s, seed)
            initial[tag] = m["spec"]["initial"]
            batches.setdefault(tag, m["rows"])
            ensure(batches[tag] == m["rows"], "Mismatched pair views")
            shared[key] = dict(model=m["model"], trace=digest(fit.ROOT / "train" / (key + ".json")))
    ensure(
        len(set(initial.values())) == len(set(batches.values())) == len(fit.SEEDS) * 3,
        "Reused seed or draws",
    )
    spec = dict(
        fits=shared,
        sources=dict(coco=digest(spoken.data.INDEX), flickr=digest(flickr_data.INDEX)),
        extraction=digest(__file__),
        comparison=digest(Path(__file__).with_name("independent_align.py")),
        groups=digest(spoken_keys.INDEX),
        sizes=SIZES,
        batch=BATCH,
    )
    if write:
        ensure(
            not LOCK.exists() and not CACHE.exists() and not (fit.ROOT / "align").exists(),
            "Already started",
        )
        LOCK.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    ensure(spec == json.loads(LOCK.read_text()), "Different encoders or comparison plan")
    return spec


def group(x, owner):
    """Average all descriptions for each scene. Also retain the first description as a control."""
    index = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    n = np.bincount(owner)
    ensure(
        np.array_equal(n, np.diff(np.r_[index, len(owner)])) and len(x) == len(owner),
        "Unsorted or missing group",
    )
    return np.add.reduceat(x.astype(float), index, axis=0) / n[:, None], x[index].astype(float)


@torch.inference_mode()
def scene(model, ds, sensor, device):
    photo = sensor == "rgb"
    rows = np.searchsorted(ds.owner, np.arange(len(ds.rgb))) if photo else np.arange(len(ds.owner))
    vectors = []
    for j in range(0, len(rows), BATCH):
        sig = ds.signal(sensor, rows[j : j + BATCH], device)
        vectors.append(fit.encode(model, sensor, sig).cpu().numpy())
    t = np.concatenate(vectors)
    return (t.astype(float), t.astype(float)) if photo else group(t, ds.owner)


def extract(part, device):
    if part == "flickr":
        ds = flickr_data.load(flickr_data.ROOT)[0]
    else:
        ds = spoken.load(part)
        keys = spoken_keys.identity({k: getattr(ds, k) for k in ("owner", "shared", "phrase")})
        ensure(
            keys == json.loads(spoken_keys.INDEX.read_text())["parts"][part], "Different gallery"
        )
    for mode, sensor in fit.KINDS.items():
        for seed in fit.SEEDS:
            name = f"{mode}_{seed}"
            model, info = load(mode, seed)
            mean, first = scene(model.to(device), ds, sensor, device)
            ensure(
                mean.shape == first.shape == (SIZES[part], fit.CFG.latent), "Missing observation"
            )
            file = CACHE / part / (name + ".npz")
            store(file, mean=mean, first=first)
            receipt = dict(file=digest(file), model=info["model"], source=digest(LOCK), part=part)
            file.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(part, name, "scenes", len(mean), flush=True)
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--extract", nargs="+", choices=PARTS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify(a.write)
    for part in a.extract or ():
        extract(part, device)
