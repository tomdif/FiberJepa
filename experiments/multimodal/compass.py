"""Export small Gram matrices for checking speech, writing and motor analogies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import speech_control, speech_world, streams
from .download import digest
from .intent import WORDS
from .robot_data import ensure, store
from .train import setup

ROOT = Path("results/multimodal/compass")
NAMES = ("shared12_s0", "shared12_s42", "shared12_s3072", "unified_s0")
WORDS4 = ("speech", "text", "cue", "motor", "observed")
BLOCKS = ("speech", "text", "motor", "blind_speech", "blind_text", "synthetic")
EXTENTS = (4, 4, 4, 8, 8)
SIZES = (4, 4, 8, 4, 4, 4)
BATCH = 16
SEED = speech_world.SEEDS["test"] + 319


def analogy(z):
    # up + down - left = right, with the analogous expressions for the other directions.
    if z.shape[-2] != 4:
        raise ValueError("Expected four directions")
    return z[..., [2, 2, 0, 0], :] + z[..., [3, 3, 1, 1], :] - z[..., [1, 0, 3, 2], :]


def forecast(net, view, query, plan=False):
    rows = []

    def read(module, inputs, output):
        rows.append(output)

    handle = net.finish.register_forward_hook(read)
    try:
        if plan:
            f = net.candidates(view, [("state", 8)], query)
        else:
            f = net.predict(view, [("state", 8)], cue=query.reshape(-1, query.shape[-1]))
    finally:
        handle.remove()
    ensure(len(rows) == 1, "Ambiguous decoder capture")
    n, k = query.shape[:2]
    return dict(
        latent=f.latent.reshape(n, k, -1),
        decoder=rows[0].reshape(n, k, -1),
        position=f.values.reshape(n, k, -1)[..., :2],
    )


def gram(items):
    """Keep inner products in float64 so subtractions also recover short edges."""
    z = torch.cat(items, dim=1).double()
    return (z @ z.transpose(1, 2)).cpu().numpy().reshape(-1, 2, z.shape[1], z.shape[1])


@torch.inference_mode()
def batch(pack, ds, w, ids, idx):
    net = pack.model
    norm = pack.calibration["tworoom"]
    d = ds.device

    def arr(k):
        return torch.as_tensor(w[k][idx], device=d)

    state = norm.normalize("state", arr("state")).repeat_interleave(2, 0)
    pictures = arr("images").flatten(0, 1)
    plans = arr("plan").repeat_interleave(2, 0)
    pos = norm.normalize("state", arr("trajectory").flatten(0, 1)[:, :, -1, :])
    n = len(state)
    clips = ds.data["audio"][torch.as_tensor(ids[idx], device=d)].flatten(0, 1)
    sound = net.observe({"audio": Signal.now(clips)})

    def across(z):
        return z.reshape(n // 2, 4, -1).repeat_interleave(2, 0)

    voice = across(net.encoder.embed(sound))
    cue = across(net.predict(sound, [("text", 0)]).latent)
    text = net.target({"text": Signal.now(encode_text(WORDS, device=d))}).expand(n, -1, -1)
    motor = net.target({"action": Signal(plans.flatten(0, 1))}).view(n, 8, -1)
    actual = net.target({"state": Signal.now(pos.flatten(0, 1))}).view(n, 8, -1)
    full = {"state": Signal.now(state), "rgb": Signal.now(pictures)}
    room = net.observe(full)
    repeat = {k: Signal.now(v.values[:, 0].repeat_interleave(4, 0)) for k, v in full.items()}
    scene = net.observe(repeat)
    blind = net.observe({"state": repeat["state"]})
    pred = [
        forecast(net, scene, cue),
        forecast(net, scene, text),
        forecast(net, room, plans, True),
        forecast(net, blind, cue),
        forecast(net, blind, text),
        forecast(net, scene, analogy(cue)),
    ]
    result = dict(key=gram([voice, text, cue, motor, actual]))
    for k in pred[0]:
        values = [v[k] for v in pred]
        if k == "position":
            values = [v - state[:, None] for v in values]
        result[k] = gram(values)
    return result


def write(name, device, ds, w, src, ids, people):
    path = Path("models/multimodal") / (name + ".pt")
    pack = load_checkpoint(path, device=device)
    blocks = []
    for j in range(0, len(ids), BATCH):
        blocks.append(batch(pack, ds, w, ids, slice(j, j + BATCH)))
    output = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    _, anon = np.unique(people, return_inverse=True)
    dest = ROOT / (name + ".npz")
    store(dest, **output, rows=ids, speaker=anon.reshape(ids.shape).astype(np.int32))
    info = dict(
        model=digest(path),
        world=digest(src),
        data=ds.sha256,
        file=digest(dest),
        code=digest(Path(__file__)),
        batch=BATCH,
        words=WORDS,
        seed=SEED,
        speakers=int(len(np.unique(people))),
        torch=str(torch.__version__),
    )
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, info["speakers"], info["file"], flush=True)


def run(a):
    device = torch.device(a.device)
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = streams.load("speech", "test", device=device, root=a.root, stats={})
    src = a.world / "test.npz"
    with np.load(src, allow_pickle=False) as f:
        w = dict(f)
    labels = np.broadcast_to(np.arange(4), (speech_world.COUNT["test"], 4))
    ids, people = speech_control.clips(ds, labels, SEED)
    actual = ds.classes[ds.data["label"].long()].cpu().numpy()[ids]
    np.testing.assert_array_equal(
        actual, np.broadcast_to([ds.labels.index(x) for x in WORDS], labels.shape)
    )
    for name in a.name:
        write(name, device, ds, w, src, ids, people)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="+", choices=NAMES)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--world", type=Path, default=speech_world.DEFAULT)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
