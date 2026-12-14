"""Check low-resolution and multiscale views against exactly the same frozen observation calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiberjepa import locations

from . import moment_data as base
from .download import digest
from .robot_data import ensure

CACHE = Path("scratch/locations")
old = base.old
TAPS = (1, 5, 9)
GAIN = 2.0


@torch.no_grad()
def encode(net, field, x, device):
    results = []
    for i in range(0, len(x), old.BLOCK):
        v = torch.as_tensor(x[i : i + old.BLOCK], device=device)
        signal = Signal(v) if field == "action" else Signal.now(v)
        maps = []
        saved = []

        def tap(_m, _args, y):
            maps.append(y)

        def check(_m, args):
            saved.append((args[1][:, 1:], args[2][:, 1:]))

        hooks = [net.encoder.read.register_forward_pre_hook(check)]
        if field in ("audio", "rgb"):
            stem = getattr(net.encoder.sensors, field).stem
            hooks.extend(stem[j].register_forward_hook(tap) for j in TAPS)
        try:
            slots = net.observe({field: signal}).slots
        finally:
            for h in hooks:
                h.remove()
        ensure(
            len(saved) == 1 and len(maps) == (3 if field in ("audio", "rgb") else 0),
            "Missing observations",
        )
        tokens, mask = saved[0]
        coarse = base.pool(field, slots, tokens, mask)[0]
        detail = locations.spatial_features(maps, tokens, mask, gain=GAIN)
        ensure(coarse.shape == detail.shape, "Unpaired readouts")
        results.append(torch.cat((coarse, detail), -1).cpu().numpy())
    return np.concatenate(results)


def build(names, device):
    old.precise(device)
    images, links, commands, _ = old.motion_data()
    clips, labels, _, _ = old.word_data(device)
    words = encode_text(old.WORDS, device=device)
    supplement = old.extra()
    for name in names:
        net = load_checkpoint(old.MODELS / (name + ".pt"), device=device).model
        prior, info = base.read(name, "spatial", "cpu")
        np.testing.assert_array_equal(prior["spoken"], labels)
        np.testing.assert_array_equal(prior["links"], links)
        files = {}
        for k, v in [
            ("rgb", images),
            ("audio", clips),
            ("text", words),
            ("action", commands),
            ("extra", supplement),
        ]:
            feats = encode(net, "action" if k == "extra" else k, v, device)
            np.testing.assert_allclose(feats[:, :768], prior[k].numpy(), atol=5e-5, rtol=1e-5)
            path = CACHE / name / (k + ".npy")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                np.save(f, np.ascontiguousarray(feats[:, 768:]), allow_pickle=False)
            files[k] = digest(path)
            print(name, k, feats.shape, flush=True)
        record = dict(
            parent=info, files=files, code=digest(__file__), op=digest(locations.__file__)
        )
        (CACHE / name / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")


def read(name, device):
    d, info = base.read(name, "spatial", device)
    path = CACHE / name
    record = json.loads((path / "receipt.json").read_text())
    ensure(
        record["parent"] == info
        and record["code"] == digest(__file__)
        and record["op"] == digest(locations.__file__),
        "Mismatched observations",
    )
    for k in ("rgb", "audio", "text", "action", "extra"):
        f = path / (k + ".npy")
        ensure(digest(f) == record["files"][k], "Mismatched features")
        detail = torch.tensor(np.load(f, allow_pickle=False), device=device)
        ensure(detail.shape == d[k].shape, "Mismatched summary size")
        d[k] = torch.cat((d[k], detail), 1)
    return d, record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=old.NAMES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    build(a.models, torch.device(a.device))
