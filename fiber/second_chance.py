"""Shorter cycles after two unfinished passes. No access to the deadline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MethodType

import torch

from .learned_paths import Proposed
from .shared.passage import lead, sustain
from .shared.tracker import rescue
from .unified import controller


@dataclass(frozen=True)
class Schedule:
    blocks: tuple[int, ...]
    spread: str = "alternate"

    def __post_init__(self):
        if (
            self.spread not in {"fixed", "alternate", "broad", "reverse"}
            or not self.blocks
            or any(n < 1 or n > 5 for n in self.blocks)
        ):
            raise ValueError("Retry schedule")

    def clock(self, t):
        if t < 50 or t % 5:
            raise ValueError("Expected full blocks after two cycles")
        cycles, phase = divmod((t - 50) // 5, sum(self.blocks))
        for i, n in enumerate(self.blocks):
            if phase < n:
                cycle = cycles * len(self.blocks) + i
                vary = (
                    self.spread == "broad"
                    or (self.spread == "alternate" and cycle % 2 == 1)
                    or (self.spread == "reverse" and cycle % 2 == 0)
                )
                return n - phase, cycle, vary
            phase -= n
        raise RuntimeError("Schedule")


OPTIONS = {"balanced": (4, 4), "early": (3, 5), "late": (5, 3), "thirds": (3, 3, 2)}
TRIALS = {
    name + "_" + mode: Schedule(blocks, mode)
    for name, blocks in OPTIONS.items()
    for mode in ("fixed", "alternate", "broad", "reverse")
}


def scheduled(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
    if elapsed < 50:
        return Proposed.decide(self, x, g, h, m, view, elapsed, prior, previous, guide)
    n, cycle, vary = self.schedule.clock(elapsed)
    base, _ = self.net.path(x, g, m, n)
    change = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
    base = lead(x, m, base, view.active, self.net, self.rule, elapsed)
    base = sustain(base, h, self.rule, elapsed, change, view.active)
    base = self.lens.adjust(view, h, base, self.rule.correct)
    if guide is not None:
        base = guide(base)
    if vary:
        bank = self.refine_bank(x, g, h, m, view, base, prior, cycle)
    else:
        bank = self.choices(x, g, h, m, view, base, prior)
    best = self.refine(x, g, h, m, view, base, bank, self.noises[n])
    return rescue(view, torch.lerp(base, best, view.active[:, None, None]), elapsed)


def build(path, device, variant):
    actor = controller(path, device)
    actor.schedule = TRIALS[variant]
    actor.decide = MethodType(scheduled, actor)
    spec = asdict(actor.schedule)
    spec["blocks"] = list(spec["blocks"])
    actor.meta.update(model="Unified with shorter retries", schedule=spec)
    del actor.meta["retry"]
    return actor
