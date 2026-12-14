"""Extract the same mean slot vector from four types of observations.

Only training episodes and training recordings enter this cache. No private
observations or individual training embeddings are distributed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass, streams
from . import mswc_followup as external
from .download import digest
from .robot_data import ensure, store
from .train import setup

CACHE = Path("scratch/potential")
MODELS = Path("models/multimodal")
NAMES = compass.NAMES[:3]
WORDS = external.WORDS[:8]
BLOCK = 256


def precise(device, seed=0):
    setup(device, seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def encode(net, sensor, data, device, batch=BLOCK):
    """All observations use the same encoder and pooled layer."""
    outputs = []
    for i in range(0, len(data), batch):
        v = torch.as_tensor(data[i : i + batch], device=device)
        signal = Signal(v) if sensor == "action" else Signal.now(v)
        h = net.observe({sensor: signal}).slots.mean(1)
        outputs.append(h.detach().cpu().numpy())
    return np.concatenate(outputs)


def word_data(device):
    source = streams.load("speech", "train", device=device)
    ids = [source.labels.index(w) for w in WORDS[:4]]
    tags = source.classes[source.data["label"].long()].cpu().numpy()
    row = np.flatnonzero(np.isin(tags, ids))
    clips = source.data["audio"][torch.as_tensor(row, device=device)].cpu().numpy()
    labels = (tags[row, None] == np.asarray(ids)[None]).argmax(-1)
    raw = external.DEST / "train.npz"
    record = json.loads(external.INDEX.read_text())["train"]
    ensure(
        record["pack"] == digest(raw)
        and record["shared_features"] == record["previous_groups"] == record["zero"] == 0,
        "Training or group overlap",
    )
    with np.load(raw, allow_pickle=False) as f:
        idx = f["label"] < len(WORDS)
        more = f["audio"][idx]
        extra = f["label"][idx]
    np.testing.assert_array_equal(np.bincount(extra), record["counts"][:8])
    return np.concatenate((clips, more)), np.r_[labels, extra], len(clips), source.sha256


def motion_data():
    # Retain every original eight-command window, including obstructed motion.
    ds = streams.load("tworoom", "train", device="cpu")
    origin = ds.rows.numpy()
    end = origin + streams.WINDOW
    visual = np.unique(np.r_[origin, end])
    ensure(len(origin) == 31202 and ds.data["action"].shape[-1] == 2, "Unexpected motion data")
    plan = ds.data["action"][ds.rows[:, None] + ds.command[None]].numpy()
    return (
        ds.data["rgb"][torch.tensor(visual)].numpy(),
        np.searchsorted(visual, np.stack([origin, end])),
        plan,
        ds.sha256,
    )


def extra(seed=481922, count=16384):
    """Variable speed with smooth perturbations. No environment or goal labels."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, (count, 1))
    axis = np.column_stack((np.cos(theta), np.sin(theta)))[:, None, :]
    speed = rng.uniform(0.05, 1, (count, 1, 1))
    x = np.linspace(0, 1, 8)[None, :, None]
    a, b = rng.normal(size=(2, count, 1, 2))
    mix = (1 - x) * a + x * b
    sigma = rng.choice([0.0, 0.05, 0.2, 0.45], size=(count, 1, 1))
    return (axis * speed + mix * sigma).clip(-1, 1).astype(np.float32)


def build(names, device):
    precise(device)
    images, links, commands, physical = motion_data()
    clips, labels, boundary, speech = word_data(device)
    words = encode_text(WORDS, device=device)
    supplement = extra()
    for name in names:
        pack = load_checkpoint(MODELS / (name + ".pt"), device=device)
        net = pack.model
        print("encoding", name, len(commands), len(images), len(clips), flush=True)
        feats = {}
        for k, v in [
            ("rgb", images),
            ("audio", clips),
            ("text", words),
            ("action", commands),
            ("extra", supplement),
        ]:
            feats[k] = encode(net, "action" if k == "extra" else k, v, device)
        path = CACHE / (name + ".npz")
        store(
            path,
            **feats,
            links=links,
            spoken=labels,
            common=np.arange(len(labels)) < boundary,
            program=commands.mean(1),
            random_program=supplement.mean(1),
        )
        spec = dict(
            model=pack.info["sha256"],
            file=digest(path),
            code=digest(__file__),
            motion=physical,
            external=digest(external.INDEX),
            speech=speech,
            torch=str(torch.__version__),
            n_images=len(images),
            n_commands=len(commands),
            n_extra=len(supplement),
            gsc=boundary,
            external_clips=len(labels) - boundary,
            counts=np.bincount(labels).tolist(),
            width=feats["rgb"].shape[-1],
        )
        path.with_suffix(".json").write_text(json.dumps(spec, indent=2) + "\n")
        print(name, spec, flush=True)


def read(name, device):
    path = CACHE / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    check(name, meta)
    ensure(digest(path) == meta["file"], "Modified private training cache")
    with np.load(path, allow_pickle=False) as f:
        return {k: torch.as_tensor(f[k], device=device) for k in f.files}, meta


def check(name, meta):
    ensure(
        meta["model"] == digest(MODELS / (name + ".pt"))
        and meta["code"] == digest(__file__)
        and meta["external"] == digest(external.INDEX)
        and meta["width"] == 192
        and meta["n_commands"] == 31202
        and meta["n_extra"] == 16384
        and meta["motion"]
        == json.loads((streams.DATA / "tworoom" / "index.json").read_text())["train"]["sha256"]
        and meta["speech"]
        == json.loads((streams.DATA / "speech" / "index.json").read_text())["train"]["sha256"],
        "Wrong training inputs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", choices=NAMES, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    build(a.models, torch.device(a.device))
