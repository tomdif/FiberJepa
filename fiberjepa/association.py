"""Compare candidate observations for a single visible sensor, in either direction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.multimodal import Signal
from fiber.multimodal.signals import STREAMS, parse

from .predictive import Predictor


class Association(NamedTuple):
    """One similarity per row and option. Scores are not calibrated probabilities."""

    forward: Tensor
    reverse: Tensor
    direct: Tensor

    @property
    def reciprocal(self):
        return 0.5 * (self.forward + self.reverse)

    @property
    def index(self):
        """Zero-based best reciprocal partner, or -1 on an exact tie."""
        value = self.reciprocal
        best = value.argmax(1)
        unique = (value == value.amax(1, keepdim=True)).sum(1) == 1
        return torch.where(unique, best, -1)


def compare(anchor, forecast, options, reverse):
    """Anchor and its prediction are [B,D]. Option tensors have shape [B,K,D]."""
    if (
        anchor.ndim != 2
        or forecast.shape != anchor.shape
        or options.ndim != 3
        or options.shape != reverse.shape
        or options.shape[::2] != anchor.shape
        or options.size(1) < 2
        or min(anchor.shape) < 1
    ):
        raise ValueError("Expected aligned rows with at least two candidate observations")

    def score(a, b):
        return F.cosine_similarity(a[:, None].float(), b.float(), dim=-1)

    return Association(score(forecast, options), score(anchor, reverse), score(anchor, options))


@torch.inference_mode()
def associate(
    predictor: Predictor,
    anchor_name: str,
    anchor: Signal,
    partner_name: str,
    options: Sequence[Signal],
) -> Association:
    """Rank possible partners by each observation's prediction of the other.

    Each row needs one observed anchor and two or more alternatives from another
    stream at the current time. The ordering of alternatives has no causal
    meaning. No candidate is withheld from comparison based on its score.
    This assumes a partner exists. The function never modifies the input or
    automatically feeds a selected value back to the model.
    """
    if (
        anchor_name not in STREAMS
        or partner_name not in STREAMS
        or anchor_name == partner_name
        or len(options) < 2
    ):
        raise ValueError("Two different sensor types and at least two candidates required")

    def read(source, signal, target):
        valid = parse(source, signal).valid
        if len(valid) != len(anchor.values) or not valid.any(1).all():
            raise ValueError("Match the batch size and supply each observation")
        net = predictor.model
        memory = net.observe({source: signal}, check=False)
        return net.encoder.embed(memory), net.predict(memory, [(target, 0)]).latent[:, 0]

    key, prediction = read(anchor_name, anchor, partner_name)
    rows = [read(partner_name, s, anchor_name) for s in options]
    keys, forecasts = (torch.stack(items, 1) for items in zip(*rows, strict=True))
    result = compare(key, prediction, keys, forecasts)
    if not torch.isfinite(torch.stack(result)).all():
        raise ValueError("Invalid association score")
    return result
