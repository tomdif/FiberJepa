"""Compare agreement on the whole key, a component, or a queried aspect.

Only the THREE caption inputs change their objective. The encoder, memory,
query structure, data, rehearsal and optimizer are held fixed.
"""

from __future__ import annotations

from itertools import combinations

import torch
from torch.nn import functional as F

from . import objective, spoken, spoken_objective
from .robot_data import ensure

RULES = ("standard", "parts", "reciprocal", "directed")
VIEWS = spoken.MODALITIES


def component(z, lexical):
    """Unit-normalize one half of a key. Only used as training supervision."""
    ensure(z.size(1) % 2 == 0, "Need an even number of coordinates")
    left, right = z.float().chunk(2, dim=1)
    return F.normalize(torch.cat((left * 0, right) if lexical else (left, right * 0), dim=1), dim=1)


def caption(model, signals, omit, rule):
    ensure(
        rule in RULES and set(signals) == set(VIEWS) and omit in VIEWS, "Unexpected views or rule"
    )
    if rule == "standard":
        return spoken_objective.batch(model, signals, omit=omit)
    keys, pred = spoken_objective.encode(model, signals)
    losses = []
    align = []
    stats = {}
    for a, b in combinations(VIEWS, 2):
        lexical = "rgb" not in (a, b)
        x, y = keys[a], keys[b]
        u, v = pred[a, b], pred[b, a]
        if rule == "parts":
            # The normalization of the target leaves the forecast free to
            # point into one component. Evaluation retains full dot products.
            x, y = component(x, lexical), component(y, lexical)
        if rule == "reciprocal":
            # A single pair objective is already symmetric. Each query
            # supplies a context-sensitive key for the other sensor.
            loss, _, _ = objective.match(u, v)
            losses.append(loss)
            logits = u.detach().float() @ v.detach().float().T
            true = torch.arange(len(logits), device=logits.device)
            stats[f"{a}_to_{b}"] = (logits.argmax(1) == true).float().mean()
            stats[f"{b}_to_{a}"] = (logits.argmax(0) == true).float().mean()
            # Anchor one ordinary key for self-supervised mixed queries.
            align.extend((objective.match(u, y)[0], objective.match(v, x)[0]))
        else:
            if rule == "directed" and not lexical:
                # A sentence key need not forget details because the image
                # cannot predict them. Retain both forecast directions.
                x = x if a == "rgb" else x.detach()
                y = y if b == "rgb" else y.detach()
            for source, target, q, k in ((a, b, u, y), (b, a, v, x)):
                loss, acc, _ = objective.match(q, k)
                losses.append(loss)
                stats[f"{source}_to_{target}"] = acc
            align.append(objective.match(x, y)[0])
    seen = {k: v for k, v in signals.items() if k != omit}
    z = spoken_objective.joint(model, seen, omit)
    target = keys[omit]
    if rule == "parts":
        target = component(target, omit != "rgb")
    mixed, acc, _ = objective.match(z, target)
    loss = torch.stack(losses).mean() + 0.25 * (torch.stack(align).mean() + mixed)
    if rule == "parts":
        # Avoid letting the projection of ordinary audio/text keys shrink
        # away when cosine is computed without the mask at evaluation.
        penalty = []
        for k, y in keys.items():
            power = y.float().chunk(2, dim=-1)[0].square().sum(-1)
            penalty.append((power - (1.0 if k == "rgb" else 0.5)).square().mean())
        loss = loss + torch.stack(penalty).mean()
    return loss, dict(stats, loss=loss, **{"joint_to_" + omit: acc})
