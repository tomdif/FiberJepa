"""Compare a single learned opening to using the same selector throughout."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from fiber.branch.bank import STRIDE, Bank, gather
from fiber.branch.features import observed, unique

from .fit import predict
from .policy import Policy
from .selection import nominate
from .targets import CONTROL, Narrow


class Opening(Bank):
    """Rank the opening once, then revert to the common proposal score."""

    def __init__(self, selector):
        super().__init__(selector.model)
        self.readout = SimpleNamespace(
            net=selector.net, projection=selector.projection, tag=selector.tag
        )

    def __call__(self, x, g, boxes, origin, tick):
        u, y, cost = super().__call__(x, g, boxes, origin, tick)
        valid = unique(u)
        f = self.readout
        out = predict(f.net, observed(x, g, boxes, origin, u, y), f.projection, f.tag)
        first = nominate(f.tag, y, g, origin, cost, out, valid)
        backup = nominate("bank", y, g, origin, cost, out, valid)
        rank = torch.where(tick.reshape(-1, 1) == 0, first, backup)
        k = rank.argmax(-1, keepdim=True)
        prefix = gather(u, k)[:, 0, :STRIDE]
        phase = gather(y, k)[:, 0, STRIDE - 1, 4:6]
        return prefix, phase, k, u, rank


def controller(tag, fit, device):
    once = tag.startswith("open_")
    base = tag.removeprefix("open_")
    policy = (Narrow if base in CONTROL else Policy)(base, fit, device)
    if once:
        policy.search = Opening(policy.search)
    return policy
