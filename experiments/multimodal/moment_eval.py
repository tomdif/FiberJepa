"""Explore the same 128 open spaces with position-dependent summaries."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiber.multimodal import encode_text, load_checkpoint

from . import moment_train as train
from . import potential_eval as prev
from .download import digest
from .robot_data import ensure, store

data = prev.data
world = prev.world
DEST = train.ROOT / "pilot"


def summaries(net, device, w, audio):
    def encode(k, d):
        return torch.from_numpy(train.source.encode(net, k, d, device))

    start = encode("rgb", w["images"])
    goal = encode("rgb", w["goal"].reshape(-1, 64, 64, 3)).unflatten(1, (world.COUNT, world.SIZE))
    text = encode("text", encode_text(data.WORDS, device=device))
    motor = encode("action", w["plan"].reshape(-1, 8, 2)).unflatten(1, (3, world.SIZE))
    voice = encode("audio", audio)
    return start, goal, text, motor, voice


@torch.inference_mode()
def eval_model(name, modes, device, w, audio):
    pack = load_checkpoint(data.MODELS / (name + ".pt"), device=device)
    rows = summaries(pack.model, device, w, audio)
    parent = prev.radial.ROOT / "out" / (name + ".npz")
    ensure(
        json.loads(parent.with_suffix(".json").read_text())["file"] == digest(parent),
        "Missing reference",
    )
    for mode in modes:
        index = train.source.KINDS.index(train.inputs(mode))
        mapping = train.load(name, mode)
        out = prev.decode(mapping, tuple(x[index] for x in rows))
        stem = name + "_" + mode
        path = DEST / (stem + ".npz")
        store(path, **out)
        record = dict(
            file=digest(path),
            spec=digest(train.ROOT / "train" / (stem + ".json")),
            chart=digest(train.MODELS / (stem + ".pt")),
            code=digest(__file__),
            base=pack.info["sha256"],
            reference=digest(parent),
            data=digest(data.external.INDEX),
        )
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print(stem, record["file"], flush=True)


def run(modes, device):
    data.precise(device)
    prev.radial.fit.verify()
    w = world.read()
    source = data.external.DEST / "dev.npz"
    ensure(
        json.loads(data.external.INDEX.read_text())["dev"]["pack"] == digest(source),
        "Changed inputs",
    )
    with np.load(source, allow_pickle=False) as f:
        audio = f["audio"][f["label"] < 8]
    for name in data.NAMES:
        eval_model(name, modes, device, w, audio)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=train.MODES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run(args.modes, torch.device(args.device))
