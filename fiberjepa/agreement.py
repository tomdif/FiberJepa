"""Check whether simultaneous streams could describe the same observation.

A frozen predictor describes each input on its own. A single small set
network compares the resulting predictions. Its inputs are cosine similarities,
never dataset names, raw pixels, episode numbers or physical readings.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from fiber.multimodal import FiberJEPA
from fiber.multimodal.signals import STREAMS, Context, parse


class Evidence(NamedTuple):
    kinds: Tensor
    vectors: Tensor
    visible: Tensor


class Agreement(NamedTuple):
    """Columns are 'consistent' followed by the input names in canonical order."""

    labels: tuple[str, ...]
    probabilities: Tensor


@torch.no_grad()
def describe(model: FiberJEPA, history: Context) -> Evidence:
    """Describe each input independently without using any future information."""
    if model.training or not history or set(history) - set(STREAMS):
        raise ValueError("Use an evaluation model and known input streams")
    codes, kinds, visible = [], [], []
    for i, name in enumerate(STREAMS):
        if name not in history:
            continue
        signal = history[name]
        present = parse(name, signal).valid.any(1)
        if visible and present.shape != visible[0].shape:
            raise ValueError("Each stream must have the same leading batch dimension")
        visible.append(present)
        kinds.append(i)
        memory = model.observe({name: signal}, check=False)
        code = model.encoder.embed(memory)
        possible = model.predict(memory, [(s, 0) for s in STREAMS], check=False).latent
        codes.append(torch.cat([code[:, None], possible], dim=1))
    return Evidence(
        torch.tensor(kinds, device=codes[0].device), torch.stack(codes, 1), torch.stack(visible, 1)
    )


def edges(evidence: Evidence) -> Tensor:
    """Ordered pair features, [batch, streams, streams, 5 + targets]."""
    kinds, vectors, _ = evidence
    key = vectors[:, :, 0]
    proposals = vectors[:, :, 1:]
    observed = key @ key.transpose(1, 2)
    # Estimate j from i, then compare to the actual representation of j.
    forward = (proposals.index_select(2, kinds) * key[:, None]).sum(-1)
    own = forward.diagonal(dim1=1, dim2=2)[:, :, None].expand_as(forward)
    estimates = torch.einsum("bitd,bjtd->bijt", proposals, proposals)
    scores = torch.stack([observed, forward, forward.mT, own, own.mT], -1)
    return torch.cat([scores, estimates], -1)


class AgreementHead(nn.Module):
    """Predict a single mismatched stream or no mismatch, using the same rule for each.

    The check is meaningful only with at least three overlapping observations.
    A result is conditional on the artificial corruption distribution used for
    training. It is not a physical sensor-failure probability.
    """

    def __init__(self, *, direct=False):
        super().__init__()
        self.direct = direct
        self.compare = nn.Sequential(
            nn.Linear(5 + len(STREAMS), 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.score = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, evidence: Evidence, *, check=True) -> Tensor:
        return self.classify(edges(evidence), evidence.visible, check=check)

    def classify(self, features: Tensor, present: Tensor, *, check=True) -> Tensor:
        """Classify an existing table of pair evidence, e.g. during fitting."""
        if self.direct:
            features = features[..., :1].expand_as(features)
        count = present.sum(1, keepdim=True)
        if check and (count < 3).any():
            raise ValueError("Need at least three visible streams per example")
        n = present.size(1)
        active = present[:, None] & ~torch.eye(n, device=present.device, dtype=torch.bool)
        x = self.compare(features)
        average = x.masked_fill(~active[..., None], 0).sum(2) / (count - 1)[:, :, None]
        maximum = x.masked_fill(~active[..., None], -torch.inf).amax(2)
        local = torch.cat([average, maximum], 2).masked_fill(~present[..., None], 0)
        context = local.sum(1, keepdim=True) / count[:, :, None]
        score = self.score(torch.cat([local, context.expand_as(local)], 2)).squeeze(-1)
        odds = score.masked_fill(~present, -torch.inf) - count.float().log()
        return torch.cat([odds.new_zeros(len(odds), 1), odds], dim=1)

    @torch.inference_mode()
    def assess(self, model: FiberJEPA, history: Context) -> Agreement:
        data = describe(model, history)
        p = self(data).softmax(dim=1)
        names = tuple(k for k in STREAMS if k in history)
        return Agreement(("consistent", *names), p)
