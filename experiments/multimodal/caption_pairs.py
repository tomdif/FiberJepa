"""Distinguish the parts of a description shared across a scene from the parts that differ."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import torch

from fiber.multimodal.training import pairs

from . import objective, spoken
from . import spoken_objective as joint
from .robot_data import ensure

MODES = ("single", "paired", "weighted", "center", "fiber")


def draw(owner, words, count, seed):
    """Choose adjacent pairs with the same photo ID and different descriptions.

    Use every image at most once per batch and every normalized sentence at
    most once. A random recording proposes the photo and its first caption.
    """
    ensure(count >= 4 and count % 2 == 0 and len(owner) == len(words), "Invalid paired batch")
    rng = np.random.default_rng(seed)
    photos = set()
    used = set()
    rows = []
    for _ in range(16):
        ids = rng.integers(len(owner), size=count * 2)
        selected = owner[ids]
        start = np.searchsorted(owner, selected, side="left")
        end = np.searchsorted(owner, selected, side="right")
        mates = rng.integers(start, end)
        for a, b, i in zip(ids, mates, selected, strict=True):
            if i in photos or words[a] == words[b] or words[a] in used or words[b] in used:
                continue
            photos.add(i)
            used.update([words[a], words[b]])
            rows.extend([a, b])
            if len(rows) == count:
                return np.array(rows)
    raise ValueError("Not enough photos with two different descriptions")


def sample(corpus, mode, count, seed, device):
    ensure(corpus.split == "train" and mode in MODES, "Training only")
    if mode == "single":
        rows = spoken.distinct(corpus.owner, corpus.phrase, count, np.random.default_rng(seed))
    else:
        rows = draw(corpus.owner, corpus.phrase, count, seed)
    g = torch.Generator(device=device).manual_seed(seed)
    return {k: corpus.signal(k, rows, device, generator=g) for k in spoken.MODALITIES}, rows


def match(x, y, photo):
    """Average cross entropy over the two equally valid targets in each direction."""
    if not photo:
        return objective.match(x, y)[:2]
    ensure(x.shape == y.shape and x.ndim == 2 and len(x) % 2 == 0 and len(x) >= 4, "Paired gallery")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, y = x.float(), y.float()
        s = x @ y.T
        scores = s / objective.TEMPERATURE
        i = torch.arange(len(s), device=x.device)

        def positive(z):
            return (z[i, i].mean() + z[i, i ^ 1].mean()) * 0.5

        ce = 0.5 * (scores.logsumexp(0).mean() + scores.logsumexp(1).mean()) - positive(scores)
        penalty = objective.penalty(x) + objective.penalty(y)
        # The uniform target distribution has entropy log(2), a constant.
        total = ce - math.log(2) + 0.25 * (1 - positive(s)) + 0.1 * penalty
        return total, (scores.argmax(-1) // 2 == i // 2).float().mean()


def transformed(x, y, deviation):
    def project(v):
        return pairs.direction(v.float().unflatten(0, (-1, 2)), deviation=deviation)

    return objective.match(project(x), project(y))[:2]


def batch(model, signals, omit, mode):
    """Train a single encoder and decoder, with no extra module for the paired loss."""
    ensure(
        set(signals) == set(spoken.MODALITIES) and mode in MODES and omit in signals,
        "Caption layout",
    )
    if mode == "single":
        return joint.batch(model, signals, omit=omit)
    key, pred = joint.encode(model, signals)
    image = []
    sentence = []
    stats = {}

    def mean(xs):
        return torch.stack(xs).mean()

    for (src, dest), q in pred.items():
        photo = "rgb" in (src, dest)
        cost, hit = match(q, key[dest], photo)
        (image if photo else sentence).append(cost)
        stats[src + "_to_" + dest] = hit
    direct = [
        match(key[a], key[b], "rgb" in (a, b))[0] for a, b in combinations(spoken.MODALITIES, 2)
    ]
    both = joint.joint(model, {k: v for k, v in signals.items() if k != omit}, omit)
    mixed, stats["joint_to_" + omit] = match(both, key[omit], omit == "rgb")
    base = mean(image + sentence) + 0.25 * mean(direct) + 0.25 * mixed
    stats["base"] = base
    loss = base
    if mode in ("weighted", "center", "fiber"):
        center = mean(image)
        delta = mean(sentence)
        if mode in ("center", "fiber"):
            c = [transformed(q, key[b], False) for (a, b), q in pred.items() if "rgb" in (a, b)]
            center = mean([v for v, _ in c])
            stats["center_hit"] = mean([v for _, v in c])
        if mode == "fiber":
            d = [transformed(q, key[b], True) for (a, b), q in pred.items() if "rgb" not in (a, b)]
            delta = mean([v for v, _ in d])
            stats["deviation_hit"] = mean([v for _, v in d])
        stats.update(image_term=center, sentence_term=delta)
        loss = base + 0.5 * center + 0.25 * delta
    return loss, dict(stats, loss=loss)
