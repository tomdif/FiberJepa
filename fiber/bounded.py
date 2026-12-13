"""Optional low-cost Unified inference, with an explicit per-call error budget.

When a search result has weight w, replacing it with the reference path
changes any bounded command coordinate by at most 2w in exact arithmetic.
This is a local statement at identical observation and memory, before any
simulator response. It gives no trajectory-level bound or safety guarantee.
"""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch.nn import functional as F

from .retry import Flexible
from .shared.passage import lead, sustain
from .shared.tracker import rescue
from .unified import controller as original

TOLERANCE = 0.002


def reference(self, x, g, h, m, view, elapsed, previous, guide):
    """The direct branch of Flexible, retaining the same full-clock suffix."""
    cfg = self.update
    short = 5 - (elapsed // 5) % 5
    base, _ = self.net.path(x, g, m, short)
    measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
    base = lead(x, m, base, view.active, self.net, self.rule, elapsed)
    base = sustain(base, h, self.rule, elapsed, measured, view.active)
    base = self.lens.adjust(view, h, base, self.rule.correct)
    if guide is not None:
        base = guide(base)
    if elapsed >= cfg.after:
        width = 5 + cfg.extra
        count = width - ((elapsed - cfg.after) // 5) % width
        if count != short:
            base = F.pad(base, (0, 0, 0, (count - short) * 5))
    return rescue(view, base, elapsed)


def conditional(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
    eligible = 2 * view.active <= self.tolerance
    number = int(eligible.sum().item())
    self.counts["requests"] += len(x)
    self.counts["eligible"] += number
    direct = None
    if number:
        direct = reference(self, x, g, h, m, view, elapsed, previous, guide)
        if number == len(x):
            self.counts["skipped"] += number
            return direct
    # Keep the original batch size, matrix dimensions and ordering when even
    # one row needs the search. Apply the same rule to each row at the end.
    full = Flexible.decide(self, x, g, h, m, view, elapsed, prior, previous, guide)
    if not number:
        return full
    return torch.where(eligible[:, None, None], direct, full)


def controller(file, device="cpu", *, tolerance=TOLERANCE):
    """Load the optional approximation as a separate policy. The file is read-only."""
    if not math.isfinite(tolerance) or not (0 <= tolerance <= 2):
        raise ValueError("Use a command tolerance in [0, 2]")
    actor = original(file, device)
    actor.tolerance = float(tolerance)
    actor.counts = dict(requests=0, eligible=0, skipped=0)
    actor.decide = MethodType(conditional, actor)
    actor.meta.update(tolerance=actor.tolerance, model="Unified with bounded search omission")
    return actor
