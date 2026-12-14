"""Learn common forward and inverse predictions at different goal distances.

An executed program and its two endpoints come from one uninterrupted
trajectory. Retrieval among alternative programs is weak supervision.
Outcomes of the alternative programs are unknown.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import Signal

from . import objective, robot_data, storage, streams
from .robot_data import ensure

SOURCES = (*robot_data.DOMAINS, "libero", "cria")
DISTANCES = (8, 12, 16, 24, 32)
DELAY = (1, 4, 8)
MODES = ("slots", "cue", "short", "replay")
OPTIONS = 8


def schedule(seed, steps, mode):
    """All active modes have identical source order and number of image pairs."""
    ensure(mode in MODES and steps > 0, "Unknown practice configuration")
    if mode == "replay":
        return [(None, None)] * steps
    rng = np.random.default_rng([7813097, seed])
    templates = [(k, d) for d in DISTANCES for k in SOURCES]
    choices = []
    while len(choices) < steps:
        for i in rng.permutation(len(templates)):
            k, d = templates[i]
            choices.append((k, 8 if mode == "short" else d))
    return choices[:steps]


def eligible(ds):
    """Every sampled row has at least 32 valid steps, even in the short control."""
    episode = ds.data["episode"]
    step = ds.data["step"]
    diffs = (episode[1:] != episode[:-1]) | (step[1:].long() != step[:-1].long() + 1)
    segment = F.pad(diffs.long().cumsum(0), (1, 0))
    rows = ds.rows
    d = max(DISTANCES)
    rows = rows[rows + d < len(segment)]
    rows = rows[segment[rows] == segment[rows + d]]
    ensure(len(rows) > 0, "No intact demonstration")
    return rows


def examples(ds, rows, offset, batch, g):
    ensure(offset in DISTANCES and batch >= OPTIONS, "Goal sampling")
    r = rows[torch.randint(len(rows), (batch,), generator=g, device=rows.device)]
    view = ds.data["rgb"]
    current = storage.select(view, r)
    future = storage.select(view, r + 8)
    desired = future if offset == 8 else storage.select(view, r + offset)
    plan = streams.take(ds.data["action"], r, ds.command)
    return current, future, desired, plan


def choices(plan, g):
    """Every proposed path was recorded. Sample distinct cyclic shifts of this batch."""
    n = len(plan)
    indexes = torch.randperm(n - 1, device=plan.device, generator=g)[: OPTIONS - 1] + 1
    order = (torch.arange(n, device=plan.device)[:, None] + F.pad(indexes, (1, 0))[None]) % n
    return plan[order]


def contrast(scores, candidates):
    """All exact copies of the program count as positives, regardless of slot."""
    valid = (candidates == candidates[:, :1]).flatten(2).all(-1)
    logits = scores.float() / 0.05
    nll = logits.logsumexp(-1) - logits.masked_fill(~valid, -torch.inf).logsumexp(-1)
    ties = scores == scores.amax(1, keepdim=True)
    top = ((valid & ties).sum(-1) / ties.sum(-1)).mean()
    return nll.mean(), top


def objective_pair(model, current, future, desired, plan, slots, g):
    def read(view):
        return model.observe({"rgb": Signal.now(view)}, check=False)

    now = read(current)
    later = read(future)
    goal = later if desired is future else read(desired)
    forward_target = model.encoder.embed(later)
    inverse = model.inverse(
        now, goal, [("action", h) for h in DELAY], slot_differences=slots, check=False
    )
    means = torch.stack([plan[:, :h].mean(1) for h in DELAY], 1)
    estimated = inverse.values[:, :, : plan.size(-1)]
    control = F.smooth_l1_loss(estimated, means, beta=0.1)
    direction = F.cosine_similarity(estimated, means, dim=-1, eps=1e-4)
    alignment = ((1 - direction) * (means.norm(dim=-1) / 0.2).clamp(max=1)).mean()
    target = model.target({"action": Signal(plan)}, check=False)
    inverse_cost, inv_hit, _ = objective.match(inverse.latent[:, -1], target)
    proposals = choices(plan, g)
    forecast = model.candidates(now, [("rgb", 8)], proposals)
    vectors = forecast.latent[:, :, 0]
    forward_cost, fwd_hit, _ = objective.match(vectors[:, 0], forward_target)
    path, chosen = contrast((vectors * forward_target[:, None]).sum(-1), proposals)
    loss = 6 * control + 0.3 * alignment + 0.15 * inverse_cost + 0.25 * forward_cost + 0.4 * path
    return loss, dict(
        control=control,
        angle_loss=alignment,
        action_hit=inv_hit,
        image_hit=fwd_hit,
        program_hit=chosen,
        path_loss=path,
        goal_loss=loss,
    )
