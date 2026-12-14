"""Estimate input compatibility with explicit sensor roles and short numeric traces."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from fiber.multimodal.signals import CHANNELS, NUMERIC, STREAMS, Context, parse

from .agreement import Agreement, describe, edges

MODES = ("roles", "latent", "history", "transfer")
TICKS = 3
WIDTH = TICKS * CHANNELS
LINK = len(STREAMS) + 5


class Nodes(NamedTuple):
    latent: Tensor
    raw: Tensor
    visible: Tensor
    kinds: Tensor


def traces(history: Context, like: Tensor):
    """Keep the last three sample positions, masks and two consecutive differences."""
    signals = []
    for k in STREAMS:
        if k not in history:
            continue
        if k not in NUMERIC:
            signals.append(like.new_zeros(len(like), 3 * WIDTH))
            continue
        s = parse(k, history[k])
        x = s.values[:, -TICKS:]
        present = s.channels[:, -TICKS:]
        t = s.times[:, -TICKS:]
        # Do not form a displacement through a missing point or equal time.
        use = present[:, 1:] & present[:, :-1] & (t[:, 1:] > t[:, :-1])[:, :, None]
        change = (x[:, 1:] - x[:, :-1]).masked_fill(~use, 0)
        change = torch.nn.functional.pad(change, (0, 0, 1, 0))
        joined = torch.cat([x.clamp(-8, 8), present.float(), change.clamp(-8, 8)], dim=2)
        signals.append(torch.nn.functional.pad(joined, (0, 0, TICKS - x.size(1), 0)).flatten(1))
    return torch.stack(signals, 1)


def nodes(evidence, history):
    code = evidence.vectors[:, :, 0]
    return Nodes(code, traces(history, code), evidence.visible, evidence.kinds)


class RelationHead(nn.Module):
    """A shared network for links and sets. No per-source parameters."""

    def __init__(self, latent: int, mode: str):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown relation study")
        self.mode = mode
        self.encode = nn.Sequential(
            nn.Linear(len(STREAMS) + latent + 3 * WIDTH, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
        )
        self.join = nn.Sequential(
            nn.Linear(LINK + 128, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )
        self.conflict = nn.Linear(32, 1)
        self.score = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, observations: Nodes, evidence: Tensor, *, check=True):
        codes, raw, present, kinds = observations
        count = present.sum(1, keepdim=True)
        if check and (count < 3).any():
            raise ValueError("Require at least three visible streams")
        b, m = present.shape
        if self.mode == "roles":
            codes = torch.zeros_like(codes)
        if self.mode in ("roles", "latent"):
            raw = torch.zeros_like(raw)
        role = torch.eye(len(STREAMS), device=codes.device)[kinds].expand(b, -1, -1)
        encoded = self.encode(torch.cat((role, codes * codes.shape[-1] ** 0.5, raw), -1))
        first = encoded[:, :, None].expand(-1, -1, m, -1)
        second = first.transpose(1, 2)
        pairs = torch.cat([evidence, first, second, (first - second).abs(), first * second], -1)
        interactions = self.join(pairs)
        needed = present[:, None] & ~torch.eye(m, device=codes.device, dtype=torch.bool)
        mean = interactions.masked_fill(~needed[..., None], 0).sum(2) / (count - 1)[:, :, None]
        maximum = interactions.masked_fill(~needed[..., None], -torch.inf).amax(2)
        local = torch.cat((mean, maximum), -1).masked_fill(~present[..., None], 0)
        global_mean = local.sum(1, keepdim=True) / count[:, :, None]
        score = self.score(torch.cat([local, global_mean.expand_as(local)], -1)).squeeze(-1)
        odds = score.masked_fill(~present, -torch.inf) - count.float().log()
        logits = torch.cat([odds.new_zeros(b, 1), odds], 1)
        return logits, self.conflict(interactions).squeeze(-1)

    @torch.inference_mode()
    def assess(self, model, history: Context) -> Agreement:
        base = describe(model, history)
        logits, _ = self(nodes(base, history), edges(base))
        names = tuple(k for k in STREAMS if k in history)
        return Agreement(("consistent", *names), logits.softmax(1))
