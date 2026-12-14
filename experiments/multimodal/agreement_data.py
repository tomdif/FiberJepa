"""Pair distinct episodes, then replace a single whole input at a time.

Generate training and evaluation inputs from the frozen model. Only numeric
comparisons between embeddings enter the small shared scorer. Never use
future values, other batch members at inference or an episode ID as features.
"""

from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from fiber.multimodal import Signal
from fiber.multimodal.signals import STREAMS
from fiberjepa.agreement import Evidence, describe, edges

from . import streams
from .robot_data import ensure

SEED = 19471
DOMAINS = streams.ROBOT
SKIP = ("droid", "soundact")
CHUNK = 128


class Panel(NamedTuple):
    features: Tensor
    tracking: dict
    names: tuple[str, ...]


def pairing(name, split, episode, labels=None, *, within=False):
    """Match two distinct episodes at similar relative progress. Adjacent rows are paired."""
    part = ("train", "dev", "test", "new_surface", "new_tasks", "novel_contact").index(split)
    rng = np.random.default_rng([SEED, DOMAINS.index(name), part, int(within)])
    ep = np.asarray(episode)
    ids, counts = np.unique(ep, return_counts=True)
    if name == "shear":
        # The simulator produces two related paths. Keep exactly one of each pair.
        ids = ids[ids % 2 == 0]
    order = np.argsort(ep, kind="stable")
    groups = dict(zip(np.unique(ep), np.split(order, counts.cumsum()[:-1]), strict=True))
    pairs = []
    for subset in np.unique(ids // 1000) if within else [None]:
        p = rng.permutation(ids if subset is None else ids[ids // 1000 == subset])
        m = min(len(p) // 2, 2048)
        ensure(m > 0, "Insufficient independent episodes")
        p = p[: 2 * m]
        if labels is not None:
            y = np.array([labels[groups[e][0]] for e in p])
            p = p[np.argsort(y, kind="stable")]
        pairs.append(p.reshape(2, m).T)
    sampled = np.concatenate(pairs)
    per = 1 if name == "shear" else 12 if split == "train" else 4
    fraction = (rng.uniform(size=(len(sampled), per)) + np.arange(per)[None]) / per
    rows = np.empty((len(sampled), per, 2), dtype=np.int64)
    for i, group in enumerate(sampled):
        for j, e in enumerate(group):
            available = groups[e]
            rows[i, :, j] = available[(fraction[i] * len(available)).astype(int)]
    if labels is not None:
        ensure((labels[rows[:, :, 0]] != labels[rows[:, :, 1]]).all(), "Identical text donor")
    return rows


def layout(ds, split, *, within=False):
    episode = ds.data["episode"][ds.rows].cpu().numpy()
    labels = ds.data["label"][ds.rows].cpu().numpy() if ds.tokens is not None else None
    pairs = pairing(ds.name, split, episode, labels, within=within)
    indexes = pairs.reshape(-1)
    rows = ds.rows[torch.as_tensor(indexes, device=ds.rows.device)]
    records = dict(
        row=rows.cpu().numpy(),
        episode=episode[indexes],
        pair=np.repeat(np.arange(len(pairs)), 2 * pairs.shape[1]),
    )
    return rows, records


def interferences(data):
    """Block zero is unmodified. Each next block swaps one stream with its mate."""
    ensure(len(data.vectors) % 2 == 0 and data.visible.all(), "Expected fully observed pairs")
    x = data.vectors
    outputs = [edges(data)]
    other = x.reshape(-1, 2, *x.shape[1:]).flip(1).flatten(0, 1)
    for k in range(x.shape[1]):
        changed = x.clone()
        changed[:, k] = other[:, k]
        outputs.append(edges(Evidence(data.kinds, changed, data.visible)))
    return torch.stack(outputs, 1)


@torch.no_grad()
def encode(bundle, name, split, device, cache, *, within=False):
    trained = split == "train"
    stats = bundle.calibration[name].stats
    ds = streams.load(
        name,
        split,
        stats=None if trained else stats,
        device=device,
        cache=cache if trained else None,
    )
    ensure(ds.stats == stats, "Changed units")
    rows, records = layout(ds, split, within=within)
    packed = []
    for piece in rows.split(CHUNK):
        w = ds.window(piece)
        history = w.history
        if w.label is not None:
            history["text"] = Signal.now(ds.tokens[w.label.long()])
        data = describe(bundle.model, history)
        marks = interferences(data)
        packed.append(marks.cpu())
    names = tuple(k for k in STREAMS if k in history)
    features = torch.cat(packed)
    ensure(len(names) >= 3 and torch.isfinite(features).all(), "Bad evidence")
    return Panel(features, records, names)


def fingerprint(panel):
    h = hashlib.sha256()
    for k in sorted(panel.tracking):
        h.update(k.encode())
        h.update(panel.tracking[k].tobytes())
    return dict(
        names=list(panel.names),
        inputs=h.hexdigest(),
        cases=len(panel.features),
        pairs=len(np.unique(panel.tracking["pair"])),
    )
