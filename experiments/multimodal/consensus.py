"""Training-only prediction of what different descriptions agree on.

The model never receives transcript words in a sound-only or image-only
prediction. The extra projection supplies a loss and is discarded after fitting.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import objective, spoken, spoken_objective
from .robot_data import ensure

MODES = ("plain", "one", "group")
WORDS = 4096
WEIGHT = 0.8
TEMPERATURE = 0.045


def terms(row):
    """Deduplicate words within each caption before counting independent mentions."""
    x = row[row != 0] - 1
    return sorted(set(re.findall(rb"[a-z0-9]+", x.tobytes().lower())))


def groups(ds):
    ensure(ds.split == "train", "Training captions only")
    n = len(ds.rgb)
    bounds = np.searchsorted(ds.owner, np.arange(n + 1))
    ensure(
        bounds[0] == 0 and bounds[-1] == len(ds.owner) and (np.diff(bounds) > 0).all(),
        "Missing description",
    )
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        # Multiple readings of one sentence carry only one vote.
        seen = set()
        counts = Counter()
        for r in range(start, end):
            phrase = ds.phrase[r]
            if phrase not in seen:
                counts.update(terms(ds.text[r]))
                seen.add(phrase)
        yield counts


@dataclass
class Targets:
    mode: str
    words: int
    indices: torch.Tensor
    weight: torch.Tensor
    info: dict

    def rows(self, ds, rows):
        ensure(ds.split == "train", "Cannot look up held-out words")
        ids = ds.owner[rows] if self.mode == "group" else rows
        ix = torch.as_tensor(ids, device=self.indices.device)
        indices = self.indices.index_select(0, ix).long()
        weight = self.weight.index_select(0, ix)
        target = weight.new_zeros((len(rows), self.words))
        return target.scatter_add_(1, indices, weight)


def build(ds, mode, device, *, limit=WORDS, minimum=10, maximum=0.20):
    ensure(
        mode in ("one", "group") and limit > 1 and minimum >= 1 and 0 < maximum <= 1, "Target mode"
    )
    n = len(ds.rgb)
    df = Counter()
    for counts in groups(ds):
        df.update(counts.keys())
    items = sorted(
        ((k, v) for k, v in df.items() if minimum <= v <= n * maximum),
        key=lambda it: (-it[1], it[0]),
    )[:limit]
    ensure(len(items) > 1, "Insufficient training words")
    lookup = {k: j for j, (k, _) in enumerate(items)}
    idf = np.sqrt(np.log((n + 1) / (np.array([v for _, v in items]) + 1)) + 1)
    source = groups(ds) if mode == "group" else (Counter(terms(row)) for row in ds.text)
    count = n if mode == "group" else len(ds.text)
    # Extend in chunks to keep costs proportional to observed descriptions.
    width = 32
    index = np.zeros((count, width), dtype="<i4")
    values = np.zeros((count, width), dtype="<f4")
    for j, counts in enumerate(source):
        keys = [lookup[w] for w in counts if w in lookup]
        if not keys:
            continue
        if len(keys) > width:
            pad = max(width, len(keys) - width)
            index = np.pad(index, ((0, 0), (0, pad)))
            values = np.pad(values, ((0, 0), (0, pad)))
            width += pad
        freq = np.array([counts[items[i][0]] for i in keys])
        mass = freq * idf[keys]
        index[j, : len(keys)] = keys
        values[j, : len(keys)] = mass / mass.sum()
    shape = (values > 0).sum(-1)
    ensure(np.allclose(values.sum(-1), shape > 0), "Invalid target mass")
    h = hashlib.sha256(b"\n".join(k for k, _ in items))
    h.update(index)
    h.update(values)
    info = dict(
        words=len(items),
        rows=count,
        empty=int((shape == 0).sum()),
        maximum=int(shape.max()),
        nonzero=int(shape.sum()),
        digest=h.hexdigest(),
    )
    return Targets(
        mode,
        len(items),
        torch.from_numpy(index).to(device),
        torch.from_numpy(values).to(device),
        info,
    )


class Readout(nn.Module):
    """One shared training projection, including for two independent nonverbal observations."""

    def __init__(self, latent, words):
        super().__init__()
        self.prototypes = nn.Parameter(torch.empty(words, latent))
        nn.init.normal_(self.prototypes, std=latent**-0.5)

    def forward(self, keys, forecast, target):
        codes = torch.cat(
            [
                keys["rgb"],
                forecast["text", "rgb"],
                forecast["audio", "rgb"],
                forecast["rgb", "text"],
                forecast["rgb", "audio"],
            ]
        )
        scale = F.normalize(self.prototypes, dim=-1, eps=1e-6)
        logits = (codes @ scale.T).float() / TEMPERATURE
        rows = target.repeat(5, 1)
        logp = F.log_softmax(logits, dim=-1)
        cost = -(rows * logp).sum() / rows.sum().clamp_min(1)
        with torch.no_grad():
            top = rows.gather(1, logp.argmax(-1, keepdim=True)) > 0
            hit = top.float().sum() / rows.sum().clamp_min(1)
        return cost, hit


def draw(ds, batch, seed, device, targets=None):
    """Use the same crop, masking, sentence and recording sampler as the first caption study."""
    ensure(ds.split == "train", "Holdout")
    rows = spoken.distinct(ds.owner, ds.phrase, batch, np.random.default_rng(seed))
    g = torch.Generator(device=device).manual_seed(seed)
    signals = {k: ds.signal(k, rows, device, generator=g) for k in spoken.MODALITIES}
    return signals, None if targets is None else targets.rows(ds, rows)


def loss(model, signals, omit, projection=None, target=None):
    ensure((projection is None) == (target is None), "Missing training targets")
    if projection is None:
        return spoken_objective.batch(model, signals, omit=omit)
    keys, forecasts = spoken_objective.encode(model, signals)
    metrics = {}
    costs = []
    align = []
    for (a, b), pred in forecasts.items():
        value, hit, _ = objective.match(pred, keys[b])
        costs.append(value)
        metrics[a + "_to_" + b] = hit
        if spoken.MODALITIES.index(a) < spoken.MODALITIES.index(b):
            align.append(objective.match(keys[a], keys[b])[0])
    other = {k: v for k, v in signals.items() if k != omit}
    mixed = spoken_objective.joint(model, other, omit)
    cost, hit, _ = objective.match(mixed, keys[omit])
    metrics["joint_to_" + omit] = hit
    base = torch.stack(costs).mean() + 0.25 * torch.stack(align).mean() + 0.25 * cost
    word, top = projection(keys, forecasts, target)
    total = base + WEIGHT * word
    return total, dict(metrics, loss=total, base_loss=base, word_loss=word, word_hit=top)
