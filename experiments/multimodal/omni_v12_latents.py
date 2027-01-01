"""Freeze and cache per-image training latents for inexpensive planning experiments."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA


@torch.inference_mode()
def encode(a):
    a.out.mkdir(parents=True, exist_ok=True)
    lk = (a.out / ".lock").open("a")
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    index = json.loads(a.index.read_text())
    if ck["meta"]["index_sha256"] != file_digest(a.index):
        raise ValueError("Model dataset mismatch")
    if json.loads((a.cache / "progress.json").read_text()) != {
        "split": file_digest(a.index),
        "processed": len(index["splits"]["train"]),
    }:
        raise RuntimeError("Incomplete data cache")
    frames = np.load(a.cache / "rgb.npy", mmap_mode="r")
    lengths = index["lengths"]
    if sum(lengths) != len(frames):
        raise ValueError("Wrong episode lengths")
    output = a.out / "codes.npy"
    meta = dict(
        source=file_digest(Path(__file__)),
        index=file_digest(a.index),
        model=file_digest(a.model),
        frames=len(frames),
        split="train",
    )
    done = a.out / "done.json"
    if done.exists():
        prior = json.loads(done.read_text())
        if prior != {**meta, "codes": file_digest(output)}:
            raise ValueError("Cache mismatch")
        return
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.07)
    model = DirectJEPA(**ck["cfg"])
    model.load_state_dict(ck["state"])
    net = model.encoder.eval().to(dev, memory_format=torch.channels_last)
    scratch = output.with_suffix(".partial")
    codes = np.lib.format.open_memmap(scratch, "w+", dtype=np.float32, shape=(len(frames), 256))
    for i in range(0, len(frames), 256):
        rgb = torch.from_numpy(frames[i : i + 256].copy()).to(dev)
        z = net(rgb).cpu().numpy()
        if not np.all(np.isfinite(z)):
            raise RuntimeError("Nonfinite embedding")
        codes[i : i + len(z)] = z
        if i % (256 * 250) == 0:
            print("Encoded", i + len(z), flush=True)
    codes.flush()
    del codes
    os.replace(scratch, output)
    save_json(done, {**meta, "codes": file_digest(output)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    encode(p.parse_args())
