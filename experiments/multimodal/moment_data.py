"""Keep mean-slot, spatial, location-scrambled and extra-slot measurements identical across fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiberjepa import moments

from . import potential_data as old
from .download import digest
from .robot_data import ensure

CACHE = Path("scratch/moments")
KINDS = ("spatial", "scrambled", "slots")


def grid(field, n, device):
    if field in ("rgb", "audio"):
        ensure(n == 16, "Unexpected patch count")
        return moments.coordinates(4, 4, device=device)
    return moments.coordinates(1, n, device=device)


def pool(field, slots, tokens, mask):
    n = tokens.size(1)
    loc = grid(field, n, tokens.device)
    g = torch.Generator().manual_seed(7511324 + n)
    scrambled = loc[torch.randperm(n, generator=g)]
    k = slots.size(1)
    i = torch.arange(k, device=slots.device)[:, None] + 0.5
    j = torch.arange(1, 4, device=slots.device)[None]
    cosines = (i * j * (torch.pi / k)).cos() * 2**0.5
    compressed = (cosines.T @ slots) / k
    values = (
        moments.moments(tokens, mask, loc),
        moments.moments(tokens, mask, scrambled),
        compressed,
    )
    return torch.stack([torch.cat((slots.mean(1), v.flatten(1)), 1) for v in values], 0)


@torch.no_grad()
def encode(net, field, x, device):
    result = []
    for i in range(0, len(x), old.BLOCK):
        v = torch.as_tensor(x[i : i + old.BLOCK], device=device)
        signal = Signal(v) if field == "action" else Signal.now(v)
        saved = []

        def save(_m, args):
            saved.append((args[1][:, 1:], args[2][:, 1:]))

        h = net.encoder.read.register_forward_pre_hook(save)
        try:
            slots = net.observe({field: signal}).slots
        finally:
            h.remove()
        ensure(len(saved) == 1, "Ambiguous token layer")
        result.append(pool(field, slots, *saved[0]).cpu().numpy())
    return np.concatenate(result, 1)


def build(names, device):
    old.precise(device)
    images, links, commands, physical = old.motion_data()
    clips, labels, boundary, speech = old.word_data(device)
    words = encode_text(old.WORDS, device=device)
    supplement = old.extra()
    for name in names:
        pack = load_checkpoint(old.MODELS / (name + ".pt"), device=device)
        prior, info = old.read(name, "cpu")
        ensure(
            info["motion"] == physical and info["speech"] == speech and info["gsc"] == boundary,
            "Unmatched views",
        )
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
            feats = encode(pack.model, "action" if k == "extra" else k, v, device)
            for j, mode in enumerate(KINDS):
                np.testing.assert_allclose(
                    feats[j, :, :192], prior[k].numpy(), atol=3e-5, rtol=1e-5
                )
                fields = feats[j, :, 192:]
                if mode == "scrambled":
                    # The mean token is unchanged. Only the two coordinate maps are permuted.
                    np.testing.assert_allclose(fields[:, :192], feats[0, :, 192:384], atol=1e-6)
                    fields = fields[:, 192:]
                path = CACHE / name / f"{k}_{mode}.npy"
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as f:
                    np.save(f, np.ascontiguousarray(fields), allow_pickle=False)
                files[path.name] = digest(path)
            print(name, k, feats.shape, flush=True)
        record = dict(
            model=pack.info["sha256"],
            parent=info,
            code=digest(__file__),
            op=digest(moments.__file__),
            files=files,
        )
        (CACHE / name / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")


def read(name, mode, device):
    ensure(mode in KINDS, "Unknown summary")
    d, meta = old.read(name, device)
    p = CACHE / name
    record = json.loads((p / "receipt.json").read_text())
    ensure(
        record["parent"] == meta
        and record["code"] == digest(__file__)
        and record["op"] == digest(moments.__file__),
        "Different example bank",
    )

    def extra(key):
        path = p / key
        ensure(digest(path) == record["files"][key], "Wrong tokens")
        return torch.tensor(np.load(path, allow_pickle=False), device=device)

    for k in ("rgb", "text", "action", "extra", "audio"):
        fields = extra(f"{k}_{mode}.npy")
        if mode == "scrambled":
            fields = torch.cat([extra(f"{k}_spatial.npy")[:, :192], fields], 1)
        d[k] = torch.cat((d[k], fields), 1)
        ensure(d[k].shape[1] == 768, "Width")
    return d, record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=old.NAMES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    build(a.models, torch.device(a.device))
