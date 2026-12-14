"""Compare exact words in the full space and scenes at a learned resolution."""

from __future__ import annotations

import numpy as np
import torch

from . import objective, spoken, spoken_objective
from .robot_data import ensure

# read an additional description, protect target keys, relative scene weight
RULES = {
    "projection": (False, False, 1.0),
    "siblings": (True, False, 1.0),
    "protected": (True, True, 1.0),
    "balanced": (True, True, 0.5),
}


def different(owner, phrase, rows, seed):
    """Start with a uniformly chosen different row of the same training image.

    Skip any exact duplicates. If none is available the row is still usable
    for the original paired objectives and is masked out of the extra loss.
    """
    keys = owner[rows]
    lo, hi = np.searchsorted(owner, keys), np.searchsorted(owner, keys, side="right")
    size = hi - lo
    random = np.random.default_rng([seed, 45764])
    chosen = lo + random.integers(np.maximum(size - 1, 1))
    chosen += ((chosen >= rows) & (size > 1)).astype(np.int64)
    for _ in range(int(size.max())):
        same = phrase[chosen] == phrase[rows]
        if not same.any():
            break
        chosen[same] = lo[same] + (chosen[same] - lo[same] + 1) % size[same]
    valid = phrase[chosen] != phrase[rows]
    ensure(np.array_equal(owner[chosen], keys), "Crossed descriptions")
    # Direct matching requires a unique phrase on each side.
    _, first = np.unique(phrase[chosen], return_index=True)
    use = np.zeros_like(valid)
    use[first] = True
    keep = valid & use
    return chosen, keep


def sample(ds, count, seed, device, rule):
    ensure(ds.split == "train" and rule in RULES, "Unexpected split")
    rows = spoken.distinct(ds.owner, ds.phrase, count, np.random.default_rng(seed))
    g = torch.Generator(device=device).manual_seed(seed)
    signals = {k: ds.signal(k, rows, device, generator=g) for k in spoken.MODALITIES}
    extra = None
    if RULES[rule][0]:
        chosen, keep = different(ds.owner, ds.phrase, rows, seed)
        ensure(keep.sum() > 1, "Too few distinct descriptions")
        extra = (
            ds.signal("text", chosen[keep], device),
            torch.as_tensor(np.flatnonzero(keep), device=device),
        )
    return signals, extra


def caption(model, batch, omit, rule):
    signals, extra = batch
    read, protected, weight = RULES[rule]
    ensure(
        read == (extra is not None) and set(signals) == set(spoken.MODALITIES) and omit in signals,
        "Wrong observations",
    )
    key, values = spoken_objective.encode(model, signals)
    c = model.coarse
    metrics = {}

    def project(k):
        # The projection still learns from matching speech to images even
        # when its gradient path into the speech key is blocked.
        z = key[k]
        return c(z.detach() if protected and k != "rgb" else z)

    scene = {k: project(k) for k in key}
    lexical = []
    visual = []
    for (a, b), q in values.items():
        broad = "rgb" in (a, b)
        x, y = (c(q), scene[b]) if broad else (q, key[b])
        loss, acc, _ = objective.match(x, y)
        (visual if broad else lexical).append(loss)
        metrics[f"{a}_to_{b}"] = acc
    exact = torch.stack(lexical).mean() + 0.25 * objective.match(key["audio"], key["text"])[0]
    coarse = torch.stack(visual).mean() + 0.125 * (
        objective.match(scene["rgb"], scene["text"])[0]
        + objective.match(scene["rgb"], scene["audio"])[0]
    )
    if extra is not None:
        signal, keep = extra
        second = model.target({"text": signal}, check=False)
        z = c(second.detach() if protected else second)
        bridge = objective.match(z, scene["text"].index_select(0, keep))[0]
        photo = objective.match(z, scene["rgb"].index_select(0, keep))[0]
        spoken_view = objective.match(z, scene["audio"].index_select(0, keep))[0]
        coarse = coarse + 0.25 * photo + 0.125 * (bridge + spoken_view)
        metrics["extra"] = z.new_tensor(len(z))
    q = spoken_objective.joint(model, {k: v for k, v in signals.items() if k != omit}, omit)
    left, right = (c(q), scene[omit]) if omit == "rgb" else (q, key[omit])
    together, acc, _ = objective.match(left, right)
    loss = exact + weight * coarse + 0.25 * together
    return loss, dict(
        metrics, loss=loss, exact=exact, scene=coarse, mixed=together, **{"joint_to_" + omit: acc}
    )
