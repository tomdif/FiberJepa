"""Test a frozen multimodal model on DROID instructions withheld from training.

The predictor receives either observations of the demonstration or the complete
instruction. No candidate labels, scene IDs, clip indices or membership flags
enter the encoder. The auxiliary wrist input is a second external camera here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import audit, droid_data, droid_words, streams, tables, train
from .download import digest
from .robot_data import ensure, store

BATCH = 32
VIEWS = ("full", "cameras", "primary", "still", "pose", "reverse", "repeat", "last")
FRAMES = (0, 7, 13, 20, 27, 34, 40, 47)
LENGTH = droid_data.FRAMES
MODES = (*VIEWS, "direct_full", "direct_primary", "from_text")
ROOT = audit.ROOT / "droid_words"


def protocol(split):
    return dict(
        part=split,
        pack=audit.pack_hash("droid", split),
        labels=digest(droid_words.INDEX),
        views=list(VIEWS),
        frames=list(FRAMES),
        batch=BATCH,
        length=LENGTH,
        converter=digest(Path(droid_words.__file__)),
        evaluator=digest(Path(__file__)),
    )


def context(data, kind):
    """Keep real sample times. Reverse the input values only for the diagnostic."""
    ensure(kind in VIEWS, "Unknown view")
    out = {}
    for k in ("rgb", "wrist", "state"):
        if kind == "pose" and k != "state":
            continue
        if kind in ("still", "primary") and k != "rgb":
            continue
        if kind == "cameras" and k == "state":
            continue
        x = data[k]
        ensure(x.shape[1] == LENGTH, "Incomplete clip")
        offsets = range(LENGTH) if k == "state" else FRAMES
        if kind in ("still", "last"):
            offsets = (LENGTH - 1,)
        indices = torch.tensor(list(offsets), device=x.device, dtype=torch.long)
        y = x.index_select(1, indices)
        if kind == "reverse":
            y = y.flip(1)
        if kind == "repeat":
            y = y[:, -1:].expand_as(y)
        out[k] = Signal(y, times=indices - (LENGTH - 1))
    return out


def observations(ds, labels):
    """Check that every video has the complete ordered group of observations."""
    n = len(labels["episode"])
    raw = ds.data
    ids = raw["episode"].view(n, LENGTH).cpu().numpy()
    t = raw["step"].view(n, LENGTH).cpu().numpy()
    ensure(
        (ids == labels["episode"][:, None]).all() and (t == np.arange(LENGTH)).all(),
        "Unmatched robot clips",
    )
    return {k: raw[k].unflatten(0, (n, LENGTH)) for k in ("rgb", "wrist", "state")}


def encode(model, source, target):
    m = model.observe(source)
    embedding = model.encoder.embed(m)
    forecast = model.predict(m, [(target, 0)]).latent[:, 0]
    return embedding, forecast


@torch.inference_mode()
def predict(model, data, text, device):
    """Score every pairing, including videos without recorded instructions."""
    sentences = []
    for start in range(0, len(text), BATCH):
        x = torch.as_tensor(text[start : start + BATCH], device=device, dtype=torch.long)
        x = x[:, (x != 0).any((0, 2))]
        sentences.append(encode(model, {"text": Signal(x, (x != 0).any(-1))}, "rgb"))
    key = torch.cat([q[0] for q in sentences])
    view = torch.cat([q[1] for q in sentences])
    scores = {k: [] for k in MODES}
    for i in range(0, len(data["rgb"]), BATCH):
        xs = {k: v[i : i + BATCH].to(device) for k, v in data.items()}
        for kind in VIEWS:
            clip, pred = encode(model, context(xs, kind), "text")
            scores[kind].append(pred @ key.T)
            if kind in ("full", "primary"):
                scores["direct_" + kind].append(clip @ key.T)
            if kind == "primary":
                scores["from_text"].append(clip @ view.T)
    return {k: torch.cat(v).cpu().numpy() for k, v in scores.items()}


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    labels = droid_words.load(a.split, a.words)
    info = protocol(a.split)
    for path in a.models:
        name = path.stem
        bundle = load_checkpoint(path, device=device, sha256=tables.identity(name))
        ds = streams.load(
            "droid", a.split, root=a.root, device="cpu", stats=bundle.calibration["droid"].stats
        )
        result = predict(bundle.model, observations(ds, labels), labels["text"], device)
        file = a.out / name / (a.split + ".npz")
        store(file, **{k: labels[k] for k in droid_words.KEYS}, **result)
        spec = dict(protocol=info, model=bundle.info["sha256"], sha256=digest(file))
        extra = file.with_suffix(".json")
        if not extra.exists():
            with extra.open("x") as f:
                f.write(json.dumps(spec, indent=2) + "\n")
        ensure(audit.record(extra) == spec, "Changed retrieval run")
        print(name, a.split, file, result["full"].shape, spec["sha256"], flush=True)
        del ds, bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--words", type=Path, default=droid_words.ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--split", choices=droid_words.SPLITS, default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
