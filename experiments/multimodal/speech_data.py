"""Pack all spoken words from Speech Commands v0.02, with the official speaker split."""

import argparse
import io
import json
import re
import tarfile
import wave
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.features import SpeechFeatures

from .download import SPEECH, catalog, digest, fetch
from .robot_data import SPLITS, ensure, store

FILE = re.compile(r"([a-z]+)/([a-z0-9]+)_nohash_\d+\.wav")


def decode(raw):
    with wave.open(io.BytesIO(raw), "rb") as f:
        ensure(
            (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000), "PCM format"
        )
        n = f.getnframes()
        ensure(0 < n <= 16000, "Duration")
        samples = np.frombuffer(f.readframes(n), dtype="<i2")
    signal = np.zeros(16000, dtype=np.float32)
    start = (16000 - n) // 2
    signal[start : start + n] = samples.astype(np.float32) / 32768.0
    return signal


def pack(root, out):
    torch.set_num_threads(2)
    fetch(next(catalog("speech", root)), True)
    names = []
    data = []
    features = SpeechFeatures()
    inputs = []
    held = {}

    def flush():
        if inputs:
            data.append(features(torch.from_numpy(np.stack(inputs))).numpy())
            inputs.clear()

    with tarfile.open(root / SPEECH, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            if name in ("testing_list.txt", "validation_list.txt"):
                part = "test" if name.startswith("test") else "dev"
                paths = archive.extractfile(member).read().decode().splitlines()
                for path in paths:
                    ensure(FILE.fullmatch(path) and path not in held, "Bad split list")
                    held[path] = part
            elif FILE.fullmatch(name):
                ensure(member.size <= 100000, "Oversized WAV")
                inputs.append(decode(archive.extractfile(member).read()))
                names.append(name)
                if len(inputs) == 256:
                    flush()
                    if len(names) % 16384 == 0:
                        print(len(names), "spoken commands", flush=True)
            elif name.endswith(".wav"):
                ensure(name.startswith("_background_noise_/"), "Unknown audio: " + name)
    flush()
    ensure(len(set(names)) == len(names) == 105829 and set(held) <= set(names), "Incomplete corpus")
    words, speakers = zip(*(FILE.fullmatch(n).groups() for n in names), strict=True)
    labels, y = np.unique(words, return_inverse=True)
    persons, speaker = np.unique(speakers, return_inverse=True)
    split = np.array([held.get(path, "train") for path in names])
    ensure(
        len(labels) == 35 and len(persons) == sum(len(set(speaker[split == s])) for s in SPLITS),
        "Label or speaker overlap",
    )
    x = np.concatenate(data)
    out = out / "speech"
    report = {}
    for s in SPLITS:
        ids = np.nonzero(split == s)[0]
        ids = ids[np.argsort(np.array(names)[ids])]
        path = out / (s + ".npz")
        store(
            path, audio=x[ids], label=y[ids].astype(np.int32), speaker=speaker[ids].astype(np.int32)
        )
        hist = np.bincount(y[ids])
        ensure(hist.shape == (35,) and min(hist) > 0, "Missing words")
        report[s] = dict(
            utterances=len(ids),
            speakers=len(set(speaker[ids])),
            counts=hist.tolist(),
            sha256=digest(path),
        )
        print(s, len(ids), report[s]["speakers"], flush=True)
    (out / "labels.json").write_text(json.dumps(labels.tolist(), indent=2) + "\n")
    (out / "index.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    pack(**vars(p.parse_args()))
