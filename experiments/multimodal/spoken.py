"""Indexed access to complete paired images, utterances and transcriptions.

Only numeric observations reach the encoder. Groups and duplicate codes are
used solely to avoid ambiguous negatives and to score multi-positive queries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch

from fiber.multimodal import Signal

from . import spoken_data as data
from .download import digest
from .robot_data import ensure

MODALITIES = ("rgb", "text", "audio")


def labels(x):
    """Identical padded byte sequences have exactly the same retrieval key."""
    flat = x.reshape(len(x), -1)
    keys = np.ascontiguousarray(flat).view(np.dtype((np.void, flat.shape[-1]))).reshape(-1)
    return np.unique(keys, return_inverse=True)[1]


def distinct(owner, phrases, count, rng):
    """Sample recordings uniformly, rejecting an already present image or exact caption."""
    ensure(2 <= count <= len(owner), "Invalid caption batch")
    pictures = set()
    words = set()
    rows = []
    for _ in range(32):
        for i in rng.integers(len(owner), size=count * 2):
            image, phrase = owner[i], phrases[i]
            if image in pictures or phrase in words:
                continue
            rows.append(i)
            pictures.add(image)
            words.add(phrase)
            if len(rows) == count:
                return np.array(rows)
    raise ValueError("Too few distinct image/text pairs")


def augment_audio(x, g):
    b, t, f, w = x.shape
    rng = torch.rand(b, 4, device=x.device, generator=g)
    bins = torch.arange(f, device=x.device)
    times = torch.arange(t * w, device=x.device)
    band = (bins - rng[:, :1] * f).abs() < rng[:, 1:2] * 3
    gap = (times - rng[:, 2:3] * t * w).abs() < rng[:, 3:] * 6
    return x.masked_fill(band[:, None, :, None] | gap.view(b, t, 1, w), 128)


def augmented_crop(x, g):
    b = x.size(0)
    v = torch.randint(data.SIZE - 64 + 1, (b, 2), device=x.device, generator=g)
    k = torch.arange(64, device=x.device)
    row = k[None, :] + v[:, :1]
    col = k[None, :] + v[:, 1:]
    z = x[torch.arange(b, device=x.device)[:, None, None], row[:, :, None], col[:, None, :]]
    gain = 0.8 + torch.rand(b, 1, 1, 1, device=x.device, generator=g) * 0.4
    offset = (torch.rand(b, 1, 1, 1, device=x.device, generator=g) - 0.5) * 24
    return ((z.float() - 128) * gain + 128 + offset).clamp(0, 255).round().byte()


@dataclass
class Corpus:
    split: str
    owner: np.ndarray
    phrase: np.ndarray
    shared: np.ndarray
    rgb: np.ndarray
    text: np.ndarray
    audio: np.ndarray

    def signal(self, name, rows, device, *, generator=None):
        """'rows' always indexes recordings, including when requesting the corresponding picture."""
        ensure(name in MODALITIES, "Unknown observation")
        if generator is not None:
            ensure(self.split == "train", "Training transforms on holdout")
        ids = self.owner[rows] if name == "rgb" else rows
        part = getattr(self, name)[ids]
        if name == "text":
            # Drop only leading blocks which are padding for every example.
            k = np.flatnonzero(part.any(axis=(0, 2)))[0]
            x = torch.from_numpy(np.ascontiguousarray(part[:, k:])).to(
                device=device, dtype=torch.long
            )
            return Signal(x, (x != 0).any(-1))
        x = torch.from_numpy(part).to(device=device)
        if name == "rgb":
            lo = (data.SIZE - 64) // 2
            x = (
                x[:, lo : lo + 64, lo : lo + 64]
                if generator is None
                else augmented_crop(x, generator)
            )
            return Signal.now(x)
        return Signal(x if generator is None else augment_audio(x, generator))

    def sample(self, count, seed, device):
        ensure(self.split == "train", "Cannot sample evaluation data for training")
        rows = distinct(self.owner, self.phrase, count, np.random.default_rng(seed))
        g = torch.Generator(device=device).manual_seed(seed)
        return {k: self.signal(k, rows, device, generator=g) for k in MODALITIES}


def load(split, root=data.ROOT):
    ensure(split in data.SPLITS, "Unknown caption partition")
    folder = root / split
    manifest = json.loads(data.INDEX.read_text())
    ensure(digest(data.PIN) == manifest["source"], "Unexpected caption sources")
    spec = manifest["splits"][split]
    for key, h in spec["files"].items():
        ensure(digest(folder / key) == h, "Changed " + key)
    with np.load(folder / "links.npz", allow_pickle=False) as links:
        owners = links["owner"]
        cross = links["shared"]
    raw = {k: np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in MODALITIES}
    n = spec["recordings"]
    ensure(
        raw["rgb"].shape == (spec["images"], data.SIZE, data.SIZE, 3)
        and raw["audio"].shape == (n, data.SEGMENTS, 64, 64)
        and raw["text"].shape == (n, spec["text_chunks"], 96)
        and all(t.dtype == np.uint8 for t in raw.values()),
        "Feature shapes",
    )
    ensure(
        len(owners) == n
        and len(cross) == n
        and np.array_equal(np.unique(owners), np.arange(spec["images"]))
        and (np.diff(owners) >= 0).all(),
        "Image grouping",
    )
    phrase = labels(raw["text"])
    ensure(
        len(np.unique(phrase)) == spec["unique_text"] and cross.sum() == spec["text_in_training"],
        "Transcript identity",
    )
    return Corpus(split, owners, phrase, cross, **raw)
