"""Compare two summaries of observed contact before sharing a previous task."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from experiments.transfer.records import require

from .model import normalize
from .reuse import Carry
from .surface import policy

CHECKS = ("late", "agree", "hint")


def weight(style, prior, total):
    """The gain can depend on observed histories, never the hidden coefficient."""
    require(style in CHECKS, "Unknown compatibility rule")
    similarity = F.cosine_similarity(prior[:, :-1], total[:, :-1], dim=-1, eps=1.0e-7)[:, None]
    # Cap the strength of the prior at four effective observations. Ignore
    # directions of near-zero vectors until some object movement is visible.
    cap = 4.0 / prior[:, -1:].clamp_min(4.0)
    seen = (total[:, -1:] / 0.5).clamp(0.0, 1.0)
    fraction = seen
    if style != "late":
        fraction = seen * torch.sigmoid(12.0 * (similarity - 0.38))
    # An alternative with a weak (0.4 observation) guess before the first push.
    if style == "hint":
        fraction = fraction + 0.1 * (1.0 - seen)
    return cap * fraction, similarity


class Compatible(Carry):
    def bind(self, style, history):
        if style in CHECKS:
            super().bind("carry", history)
            self.style = style
        else:
            super().bind(style, history)

    def blend(self):
        if self.style not in CHECKS:
            return super().blend()
        gain, dot = weight(self.style, self.donor, self.total)
        self.score.copy_(dot)
        return normalize(self.total + self.donor * gain), gain


def build(name, seed):
    model = policy(name, seed)
    parent = model.policy
    parent.solver = Compatible(parent.solver)
    return model
