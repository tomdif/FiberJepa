"""Export anonymous sufficient statistics for all registered views through one predictor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass
from . import radial_fit as fit
from .download import digest
from .robot_data import ensure, store
from .train import setup

world = fit.world
source = fit.source
ROOT = fit.ROOT
SENSORS = ("voice", "text", "straight", "left_curve", "right_curve", "picture")


def compress(name, z, position, control, scale):
    """Keep global predictions, four distances, two agreement baselines and references."""
    rule = fit.fit(name)
    x = z.cpu().double()
    first, d2 = rule.project(x)
    with np.load(fit.earlier.ROOT / "fit" / (name + ".npz"), allow_pickle=False) as f:
        wanted = [fit.earlier.MODES.index(k) for k in ("paired", "direct")]
        w = torch.tensor(f["weight"][wanted])
        b = torch.tensor(f["bias"][wanted])
        alt = torch.einsum("...d,mdv->...mv", x, w) + b
    return torch.cat(
        [first, d2, alt.flatten(-2), position.double().cpu() * scale, control.double().cpu()], -1
    ).numpy()


def speech_rows(net, scene, current, audio, which, lookup):
    device = current.device
    records = []
    for i in range(0, len(audio), 128):
        s = slice(i, i + 128)
        observed = Signal.now(torch.tensor(audio[s], device=device))
        cue = net.predict(net.observe({"audio": observed}), [("text", 0)]).latent[:, 0]
        ids = torch.tensor(which[s], device=device)
        h, y = fit.earlier.interchange.predictions(net, fit.earlier.index(scene, ids), cue)
        records.append((h, y - current[ids], lookup(cue)))
    return [torch.cat(col) for col in zip(*records, strict=True)]


@torch.inference_mode()
def run(name, device, data, meta, audio):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    net = pack.model
    scale = torch.tensor(pack.calibration["tworoom"].stats["state"][1][:2], dtype=torch.float64)
    hf = fit.earlier.hf
    scene, current = hf.scene_for(
        pack,
        torch.tensor(data["images"], device=device),
        torch.tensor(data["state"], device=device),
    )
    words = net.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    axes = torch.tensor(world.room.AXES, device=device)

    def lookup(q):
        return axes[(q @ words.T).argmax(-1)]

    h, p, c = speech_rows(net, scene, current, audio, meta["scene"], lookup)
    result = dict(voice=compress(name, h, p, c, scale))
    query = words.expand(len(current), -1, -1)
    named = compass.forecast(net, hf.repeat(scene, 4), query)
    result["text"] = compress(
        name, named["decoder"], named["position"] - current[:, None], lookup(query), scale
    )
    k = world.SIZE
    for j, tag in enumerate(SENSORS[2:5]):
        inputs = torch.tensor(data["plan"][j], device=device).expand(len(current), -1, -1, -1)
        h = compass.forecast(net, scene, inputs, True)
        p = h["position"] - current[:, None]
        result[tag] = compress(name, h["decoder"], p, inputs.mean(-2), scale)
        if not j:
            result["candidate"] = p.cpu().numpy()

    # The picture is supplied as a goal, with no source heading, labels or action sequence.
    goals = torch.as_tensor(data["goal"], device=device).flatten(0, 1)
    keys = torch.cat([net.target({"rgb": Signal.now(u)}) for u in goals.split(128)])
    held = hf.repeat(scene, k)
    inv = net.predict(held, [("action", 8)], cue=keys).values[:, 0, :2].reshape(len(current), k, 2)
    h = compass.forecast(net, held, keys.reshape(len(current), k, -1))
    result["picture"] = compress(name, h["decoder"], h["position"] - current[:, None], inv, scale)
    path = ROOT / "out" / (name + ".npz")
    store(path, **meta, **result, scale=scale.numpy())
    log = dict(
        file=digest(path),
        model=pack.info["sha256"],
        lock=digest(fit.LOCK),
        torch=str(torch.__version__),
        inputs=SENSORS,
    )
    path.with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")
    print(name, log["file"], flush=True)


def evaluate(device):
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit.verify()
    inputs = world.read()
    path = source.DEST / "dev.npz"
    ensure(
        digest(path) == json.loads(source.INDEX.read_text())["dev"]["pack"],
        "Unexpected audio input",
    )
    with np.load(path, allow_pickle=False) as f:
        select = f["label"] < 8
        audio = f["audio"][select]
        meta = {k: f[k][select] for k in ("label", "repeated", "group")}
    _, meta["group"] = np.unique(meta["group"], return_inverse=True)
    meta["scene"] = fit.scenes(len(audio))
    for name in compass.NAMES:
        run(name, device, inputs, meta, audio)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    evaluate(torch.device(p.parse_args().device))
