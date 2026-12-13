"""Label-free geometry and training-only neighborhoods over candidate futures.

No absolute simulator pose, identifier or list position is available to a
selector. The terminal version receives only the two 192-D normalized
differences and two ordinal costs exported for the external reference.
"""

from __future__ import annotations

import torch
from torch.nn.functional import normalize

VIEWS = ("terminal", "trajectory", "commands", "full", "bare")


def rank(values):
    """Tie-averaged fractional ranks, independent of the storage order."""
    a = values.unsqueeze(-1)
    b = values.unsqueeze(-2)
    return ((a > b).sum(-1) + 0.5 * ((a == b).sum(-1) - 1)) / (values.shape[-1] - 1)


def gram(x):
    z = normalize(x.float(), dim=-1)
    return (z @ z.transpose(-2, -1)).clamp(-1.0, 1.0)


def ensemble(embeddings):
    a, b = embeddings
    return [a, b, (a + b) * 0.5]


def common(fields):
    t = fields["features"]
    ranks = t[..., 384:]
    if t.shape[-1] != 386:
        raise ValueError("Wrong reference representation")
    return ranks, ensemble([gram(t[..., :192]), gram(t[..., 192:384])])


def costs(x):
    a, b = x.unbind(-1)
    mix = 0.42 * a + 0.58 * b
    bank = [a, b, mix, (a - b).abs(), torch.minimum(a, b), torch.maximum(a, b), rank(mix)]
    return torch.stack(
        [q for p in bank for q in (p, torch.log(0.012 + p), torch.exp(-9.0 * p))], -1
    )


def pool(matrices, ranks):
    """Is the forecast near other plausible terminal outcomes in each space?"""
    a, b = ranks.unbind(-1)
    mix = 0.42 * a + 0.58 * b
    best = (-mix * 29.0).softmax(-1)
    top = (-mix * 8.0).softmax(-1)
    refs = torch.stack([best, top, (-a * 16).softmax(-1), (-b * 16).softmax(-1)], -1)
    width = a.shape[-1]
    eye = torch.eye(width, device=a.device, dtype=torch.bool)
    out = []
    for sim in matrices:
        other = sim.masked_fill(eye, -2.0)
        nn = other.topk(24).values
        typical = sim.mean(-1)
        scale = sim.std((-1, -2), keepdim=True).clamp_min(1.0e-5)
        near = (sim / scale).masked_fill(eye, -1.0e5)
        out.extend(
            [typical, rank(-typical), sim.std(-1), nn[..., 0], nn[..., 3], nn[..., 11], nn[..., 23]]
        )
        similarity = sim @ refs
        out.extend(similarity.unbind(-1))
        out.extend((similarity - typical[..., None]).unbind(-1))
        # How good are nearby alternatives under each frozen goal cost?
        target = torch.stack([mix, a, b, (a - b).abs(), (mix < 0.15).float()], -1)
        for tau in (0.26, 1.0):
            w = (near / tau).softmax(-1)
            avg = w @ target
            out.extend(avg.unbind(-1))
            out.extend([avg[..., 0] - mix, (w.square()).sum(-1)])
    if len(matrices) > 1:
        discord = (matrices[0] - matrices[1]).abs()
        out.extend([discord.mean(-1), discord.amax(-1), (discord @ best.unsqueeze(-1)).squeeze(-1)])
    return torch.stack(out, -1)


def along(fields):
    curves = []
    similarities = []
    for w in ("lewm", "tdjepa"):
        path = fields[w + "_future"].float()
        goal = fields[w + "_goal"][:, None, None].float()
        gap = (path - goal).square().mean(-1)
        velocity = path[:, :, 1:] - path[:, :, :-1]
        lengths = velocity.square().mean(-1).sqrt()
        length = (path[:, :, 0] - path[:, :, -1]).square().mean(-1).sqrt()
        curves.extend(
            [
                gap,
                rank(gap.transpose(1, 2)).transpose(1, 2),
                gap[:, :, :-1] - gap[:, :, 1:],
                lengths,
                (length / lengths.sum(-1).clamp_min(1.0e-6)).unsqueeze(-1),
            ]
        )
        similarities.append(gram(normalize(path - goal, dim=-1).flatten(2)))
    return curves, ensemble(similarities)


def commands(u):
    u = u.float()
    z = u.flatten(2)
    center = z.median(1, keepdim=True).values
    candidates = [z, u.diff(dim=2).flatten(2), u.cumsum(2).flatten(2)]
    features = []
    for x in (z, u.cumsum(2).flatten(2)):
        residual = x - x.median(1, keepdim=True).values
        near = residual.square().mean(-1).sqrt()
        speed = x.abs().mean(-1)
        features.append(torch.stack([near, rank(near), speed, rank(speed)], -1))
    return features, [gram(q) for q in candidates], (z - center).square().sum(-1)


@torch.no_grad()
def inputs(fields, view):
    if view not in VIEWS:
        raise ValueError("Input view")
    if view == "bare":
        actions, sm, _ = commands(fields["candidate_actions"])
        # Geometry of the available commands alone. No latent or goal input.
        prior = torch.stack([a[..., 1] for a in actions], -1)
        return torch.cat([*actions, pool(sm, prior)], -1)
    ranks, predicted = common(fields)
    x = [costs(ranks), pool(predicted, ranks)]
    if view in ("trajectory", "full"):
        path, sm = along(fields)
        x.extend([*path, pool(sm, ranks)])
    if view in ("commands", "full"):
        actions, sm, _ = commands(fields["candidate_actions"])
        x.extend([*actions, pool(sm, ranks)])
    return torch.cat(x, -1)


def kernel(sim):
    """Causal ordering matters only in Branch. These are alternative whole plans."""
    scale = sim.std((-1, -2), keepdim=True).clamp_min(1.0e-5)
    idx = torch.eye(sim.shape[-1], device=sim.device, dtype=torch.bool)
    return (sim / scale).masked_fill(idx, -1.0e5)


@torch.no_grad()
def profile(fields, success):
    """A local execution target available only in the fitting pool.

    Each value asks how often *other* physically executed candidate plans
    with similar modeled outcomes succeeded. The candidate's own outcome
    has zero weight. Never use this function when selecting a test action.
    """
    ranks, matrices = common(fields)
    a, b = ranks.unbind(-1)
    mix = 0.42 * a + 0.58 * b
    penalties = (mix * 0.0, -mix * 16.0, -a * 12.0, -b * 12.0)
    response = []
    for sim in matrices:
        k = kernel(sim)
        for tau in (0.13, 0.35, 1.0):
            for prior in penalties:
                prob = (k / tau + prior[:, None, :]).softmax(-1)
                response.append((prob @ success.float().unsqueeze(-1)).squeeze(-1))
    return torch.stack(response, -1)
