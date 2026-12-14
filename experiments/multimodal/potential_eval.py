"""Read words, recordings, programs and goal images through a shared potential.

Only the exploratory radial panel is consumed here. No simulator state is
passed to the potential. The unchanged candidate scorer uses scene and state.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiber.multimodal import encode_text, load_checkpoint

from . import potential_train as train
from . import radial_eval as radial
from .download import digest
from .robot_data import ensure, store

data = train.data
world = radial.world
DEST = train.ROOT / "pilot"
SOURCES = (*radial.SENSORS, "other_text")


def summaries(net, device, w, audio):
    def encode(k, d):
        return torch.from_numpy(data.encode(net, k, d, device))

    poses = encode("rgb", w["images"])
    goals = encode("rgb", w["goal"].reshape(-1, 64, 64, 3)).unflatten(0, (world.COUNT, world.SIZE))
    text = encode("text", encode_text(data.WORDS, device=device))
    program = encode("action", w["plan"].reshape(-1, 8, 2)).unflatten(0, (3, world.SIZE))
    voice = encode("audio", audio)
    return poses, goals, text, program, voice


def decode(net, x):
    start, end, text, plan, voice = x
    motor = net(plan)
    named = net(text)
    v = dict(
        voice=net(voice),
        picture=net.between(start[:, None], end),
        text=named[:4],
        other_text=named[4:],
    )
    v.update(dict(zip(radial.SENSORS[2:5], motor, strict=True)))
    return {k: v[k].cpu().numpy() for k in SOURCES}


@torch.inference_mode()
def eval_model(name, modes, device, w, audio):
    pack = load_checkpoint(data.MODELS / (name + ".pt"), device=device)
    rows = summaries(pack.model, device, w, audio)
    parent = radial.ROOT / "out" / (name + ".npz")
    ensure(
        json.loads(parent.with_suffix(".json").read_text())["file"] == digest(parent),
        "Earlier choices",
    )
    for mode in modes:
        h = train.load(name, mode)
        out = decode(h, rows)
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


def run(names, modes, device):
    data.precise(device)
    radial.fit.verify()
    w = world.read()
    source = data.external.DEST / "dev.npz"
    ensure(
        json.loads(data.external.INDEX.read_text())["dev"]["pack"] == digest(source),
        "Different clips",
    )
    with np.load(source, allow_pickle=False) as f:
        audio = f["audio"][f["label"] < 8]
    for name in names:
        eval_model(name, modes, device, w, audio)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=data.NAMES, default=data.NAMES)
    p.add_argument("--modes", nargs="+", choices=train.MODES, default=train.MODES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run(args.models, args.modes, torch.device(args.device))
