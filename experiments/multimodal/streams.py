"""Verified, episode-aware sampling. Domain names select files, never network branches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from fiber.multimodal import Signal, encode_text

from . import storage
from .download import digest
from .robot_data import DOMAINS, HISTORY, WINDOW, ensure, valid_rows

ROBOT = (*DOMAINS, "libero", "droid", "shear", "soundact", "cria")
STANDARD = (*ROBOT, "speech")
ALL = (*STANDARD, "wisdm")


def lookback(name):
    return 63 if name == "wisdm" else HISTORY


HORIZONS = (1, 4, 8)
DEFAULT = Path("scratch/joint")
DATA = Path("benchmarks/multimodal/data")


def moments(data):
    out = {}
    for name in ("state", "touch"):
        if name in data:
            x = np.asarray(data[name], np.float64)
            out[name] = [x.mean(0).tolist(), x.std(0).clip(min=1e-4).tolist()]
    # All actuators use the recorded units. In particular, dyadic matched
    # commands in the pad experiment stay exactly representable.
    return out


def normalize(data, stats):
    for name, (mean, std) in stats.items():
        ensure(
            len(mean) == len(std) == data[name].shape[-1] and min(std) > 0, "Wrong normalization"
        )
        data[name] = (
            (data[name] - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
        ).astype(np.float32)
    return data


def take(x, rows, offsets):
    ix = rows[:, None] + offsets[None]
    return storage.select(x, ix.flatten()).unflatten(0, ix.shape)


class Window(NamedTuple):
    history: dict[str, Signal]
    plan: Tensor | None
    future: dict[str, Tensor]
    label: Tensor | None


@dataclass
class Dataset:
    name: str
    data: dict[str, Tensor]
    rows: Tensor
    stats: dict
    sha256: str
    labels: list[str]
    tokens: Tensor | None
    classes: Tensor | None
    history: Tensor
    past: Tensor
    future: Tensor
    command: Tensor

    @property
    def device(self):
        return self.rows.device

    def random(self, count, generator):
        request = torch.randint(len(self.rows), (count,), device=self.device, generator=generator)
        return self.rows.index_select(0, request)

    def window(self, rows):
        """Build past signals and future targets through separate indexing paths."""
        x = self.data
        if "audio" in x and "state" not in x:
            return Window(
                {"audio": Signal.now(storage.select(x["audio"], rows))},
                None,
                {},
                x["label"].index_select(0, rows),
            )
        history = {}
        future = {}
        for k in ("state", "touch"):
            if k in x:
                history[k] = Signal(take(x[k], rows, self.history))
                future[k] = take(x[k], rows, self.future)
        for k in ("rgb", "wrist"):
            if k in x:
                # Two images of history. Keep the exact timestamp of the older one.
                history[k] = Signal(take(x[k], rows, self.history[::2]), times=self.history[::2])
                future[k] = storage.select(x[k], rows + WINDOW)
        if "audio" in x:
            stamp = self.history[::2]
            future["audio"] = storage.select(x["audio"], rows + WINDOW)
            history["audio"] = Signal(
                take(x["audio"], rows, stamp), take(x["step"], rows, stamp) >= 2, times=stamp
            )
        plan = None
        if "action" in x:
            history["action"] = Signal(take(x["action"], rows, self.past), times=self.past)
            plan = take(x["action"], rows, self.command)
        label = x["label"].index_select(0, rows) if "label" in x else None
        return Window(history, plan, future, label)


def load(name, split="train", *, root=DEFAULT, device="cpu", stats=None, verify=True, cache=None):
    ensure(
        name in ALL
        and split in ("train", "dev", "test", "new_tasks", "new_surface", "novel_contact", "watch"),
        "Unknown split",
    )
    path = Path(root) / name / (split + ".npz")
    checksum = digest(path)
    meta = json.loads((path.parent / "index.json").read_text())
    ensure(checksum == meta[split]["sha256"], "Data changed after packing")
    if verify:
        fixed = json.loads((DATA / name / "index.json").read_text())
        ensure(
            meta[split] == fixed[split],
            "Wrong benchmark input. For independent preprocessing, use --repacked.",
        )
    raw = storage.open_arrays(path, checksum, cache=cache)
    if split == "train":
        ensure(stats is None, "Always estimate training statistics from the training split")
        stats = moments(raw)
    else:
        ensure(stats is not None, "Evaluation requires training statistics")
    normalize(raw, stats)
    ensure(
        all(v.dtype.kind in "uib" or np.isfinite(v).all() for v in raw.values()), "Nonfinite data"
    )
    if "episode" in raw:
        rows = valid_rows(raw["episode"], raw["step"], history=lookback(name))
        ensure(len(rows) == meta[split]["windows"], "Window count")
    else:
        rows = np.arange(len(raw["audio"]))
        ensure(len(rows) == meta[split]["utterances"], "Utterance count")
    labels = []
    tokens = classes = None
    if "label" in raw:
        labels = json.loads((path.parent / "labels.json").read_text())
        if verify:
            ensure(
                labels == json.loads((DATA / name / "labels.json").read_text()), "Label mismatch"
            )
        keys = np.unique(raw["label"]).astype(np.int64)
        ensure(keys.min() >= 0 and keys.max() < len(labels), "Unknown label")
        # Only embed words and instructions actually in this split.
        classes = torch.tensor(keys, device=device)
        tokens = encode_text([labels[k] for k in keys], device=device)
        raw["label"] = np.searchsorted(keys, raw["label"])
    data = storage.tensors(raw, device)
    return Dataset(
        name,
        data,
        torch.tensor(rows, dtype=torch.long, device=device),
        stats,
        checksum,
        labels,
        tokens,
        classes,
        torch.arange(-lookback(name), 1, device=device),
        torch.arange(-HISTORY, 0, device=device),
        torch.tensor(HORIZONS, device=device),
        torch.arange(WINDOW, device=device),
    )


@dataclass
class Exploration:
    """Row order is group, scene, control. Use the existing TwoRoom calibration."""

    data: dict[str, Tensor]
    stats: dict
    sha256: str
    name: str = "explore"

    @property
    def device(self):
        return self.data["state"].device

    def draw(self, batch, generator):
        ensure(batch % 4 == 0, "Need complete intervention groups")
        ids = torch.randint(
            len(self.data["state"]), (batch // 4,), device=self.device, generator=generator
        )

        def pick(k):
            return storage.select(self.data[k], ids)

        state = pick("state").repeat_interleave(4, 0)
        image = pick("rgb").flatten(0, 1).repeat_interleave(2, 0)
        plan = pick("action")[:, None].expand(-1, 2, -1, -1, -1).flatten(0, 2)
        history = {"state": Signal.now(state), "rgb": Signal.now(image)}
        future = {"state": pick("trajectory").flatten(0, 2), "rgb": pick("target").flatten(0, 2)}
        return Window(history, plan, future, None)


def exploration(root, device, stats, verify=True, cache=None):
    path = root / "explore" / "train.npz"
    record = json.loads((path.parent / "index.json").read_text())["train"]
    checksum = digest(path)
    ensure(checksum == record["sha256"], "Damaged exploration pack")
    if verify:
        ensure(
            record == json.loads((DATA / "explore" / "index.json").read_text())["train"],
            "Wrong exploration pack",
        )
    g = record["groups"]
    shape = dict(
        state=(g, 2),
        rgb=(g, 2, 64, 64, 3),
        action=(g, 2, 8, 2),
        trajectory=(g, 2, 2, 8, 2),
        target=(g, 2, 2, 64, 64, 3),
    )
    raw = storage.open_arrays(path, checksum, cache=cache)
    ensure(
        set(raw) == set(shape)
        and all(
            raw[k].shape == v and (raw[k].dtype.kind in "uib" or np.isfinite(raw[k]).all())
            for k, v in shape.items()
        ),
        "Exploration dimensions",
    )
    u = raw["action"]
    ensure(np.array_equal(u[:, 0], u[:, 1, ::-1]), "Intervention mismatch")
    mean, std = [np.asarray(z, np.float32) for z in stats["state"]]
    raw["state"] = (raw["state"] - mean) / std
    raw["trajectory"] = (raw["trajectory"][:, :, :, np.array(HORIZONS) - 1, :] - mean) / std
    print("Loaded", g, "matched exploration groups", flush=True)
    return Exploration(storage.tensors(raw, device), stats, checksum)


def load_train(names, *, root, device, verify, cache=None):
    result = {}
    for name in names:
        ds = load(name, root=root, device=device, verify=verify, cache=cache)
        result[name] = ds
        print("Loaded", name, len(ds.rows), "training samples", flush=True)
    return result
