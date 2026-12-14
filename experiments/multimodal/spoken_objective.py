"""Single-sensor and mixed-context predictions on fully aligned descriptions.

Every target is independently encoded. The input to a retrieval prediction
never contains its own target, even in the mixed-observation condition.
"""

from __future__ import annotations

from itertools import combinations

import torch

from . import objective
from .robot_data import ensure
from .spoken import MODALITIES


def goals(source, bridge):
    """The bridge control sees photo/text and audio/text pair losses only."""
    return [k for k in MODALITIES if k != source and (not bridge or "text" in (source, k))]


def encode(model, observations, *, bridge=False):
    keyed = {}
    predicted = {}
    for k in MODALITIES:
        x = model.observe({k: observations[k]}, check=False)
        keyed[k] = model.encoder.embed(x)
        targets = goals(k, bridge)
        result = model.predict(x, [(name, 0) for name in targets], check=False).latent
        for name, q in zip(targets, result.unbind(1), strict=True):
            predicted[k, name] = q
    return keyed, predicted


def joint(model, observed, target):
    ensure(target in MODALITIES and set(observed) == set(MODALITIES) - {target}, "Target leakage")
    return model(observed, [(target, 0)], check=False).latent[:, 0]


def batch(model, signals, *, omit, bridge=False):
    """Average each family of objectives before applying its weight."""
    ensure(set(signals) == set(MODALITIES) and omit in MODALITIES, "Caption schema")
    key, targets = encode(model, signals, bridge=bridge)
    pairs = []
    direct = []
    scores = {}
    for (first, second), forecast in targets.items():
        cost, top1, _ = objective.match(forecast, key[second])
        pairs.append(cost)
        scores[first + "_to_" + second] = top1
    for a, b in combinations(MODALITIES, 2):
        if (a, b) in targets:
            direct.append(objective.match(key[a], key[b])[0])
    loss = torch.stack(pairs).mean() + 0.25 * torch.stack(direct).mean()
    if not bridge:
        other = {k: v for k, v in signals.items() if k != omit}
        cost, hit, _ = objective.match(joint(model, other, omit), key[omit])
        loss = loss + 0.25 * cost
        scores["joint_to_" + omit] = hit
    return loss, dict(scores, loss=loss)
