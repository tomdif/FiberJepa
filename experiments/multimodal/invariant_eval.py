"""English MLCommons test clips. No test words or movement labels reach the predictor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass, interchange, parity_eval
from . import harmonic_fit as hf
from . import invariant_fit as fit
from . import mswc_data as source
from .download import digest
from .robot_data import ensure, store
from .train import setup

SEED = 198823
RULES = (*fit.MODES, "physical", "lookup", "key")
ROOT = fit.ROOT


def assign(n):
    return np.random.default_rng(SEED).permutation(np.arange(n) % hf.hw.COUNT)


def calibrate(v, params):
    return np.einsum("...d,mdk->...mk", v.astype(float), params["weight"]) + params["bias"]


def controls(h, pred, positions, words, cues, scale, frame, centers):
    effect = (pred - positions) * scale
    repr3 = frame.encode(h)
    index = (repr3[:, None] - frame.encode(centers)[None]).square().sum(-1).argmin(-1)
    direct = (cues @ words.T).argmax(-1)
    axes = torch.as_tensor(hf.hw.room.AXES, device=h.device)
    return torch.stack([effect, axes[index], axes[direct]], dim=1)


@torch.inference_mode()
def test(name, audio, scenes, device):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    net = pack.model
    frame = parity_eval.load_frames(name, device)[0]["cycle"]
    with np.load(parity_eval.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as z:
        centers = torch.tensor(z["centers"], device=device, dtype=torch.float32)
    with np.load(hf.ROOT / "circle.npz", allow_pickle=False) as data:
        rgb = torch.tensor(data["images"], device=device)
        pos = torch.tensor(data["state"], device=device)
    env, current = hf.scene_for(pack, rgb, pos)
    scale = current.new_tensor(pack.calibration["tworoom"].stats["state"][1][:2])
    keys = net.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    scores = []
    with np.load(ROOT / "fit" / (name + ".npz"), allow_pickle=False) as z:
        weights = {"weight": z["weight"], "bias": z["bias"]}
    for i in range(0, len(audio), 128):
        s = slice(i, i + 128)
        idx = torch.as_tensor(scenes[s], device=device)
        memory = fit.index(env, idx)
        signal = Signal.now(torch.tensor(audio[s], device=device))
        cues = net.predict(net.observe({"audio": signal}), [("text", 0)]).latent[:, 0]
        h, y = interchange.predictions(net, memory, cues)
        controls_y = controls(h, y, current[idx], keys, cues, scale, frame, centers)
        v = calibrate(h.cpu().numpy(), weights)
        scores.append(np.concatenate((v, controls_y.cpu().numpy()), axis=1))
    return np.concatenate(scores)


def run(device):
    fit.verify()
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = json.loads(source.INDEX.read_text())
    ensure(src["pack"] == digest(source.DEST), "Different word set")
    with np.load(source.DEST, allow_pickle=False) as f:
        audio = f["audio"]
        labels = f["label"].astype(np.int32)
        group = f["group"].astype(np.int32)
    np.testing.assert_array_equal(np.bincount(labels), source.EXPECTED)
    ensure(
        audio.shape == (len(labels), 64, 64)
        and audio.dtype == np.uint8
        and len(group) == len(labels),
        "Bad input",
    )
    scenes = assign(len(audio))
    for name in compass.NAMES:
        result = test(name, audio, scenes, device)
        path = ROOT / "out" / (name + ".npz")
        store(path, scene=scenes, label=labels, group=group, direction=result)
        meta = dict(
            lock=digest(fit.LOCK),
            file=digest(path),
            model=digest(Path("models/multimodal") / (name + ".pt")),
            source=src["pack"],
            methods=RULES,
            torch=str(torch.__version__),
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(name, meta["file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(torch.device(p.parse_args().device))
