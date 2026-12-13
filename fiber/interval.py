"""Execute a ten-command block from one actual observation.

One option predicts the missing midpoint code using the existing latent
dynamics model. It never calls a simulator or invents a replacement RGB
measurement. The following call receives the next real observation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .learned_paths import build as proposed
from .shared.interface import SIZE, history


@dataclass(frozen=True)
class Interval:
    stages: tuple[int, ...]
    predict: bool = True

    def __post_init__(self):
        if not self.stages or any(n < 1 or n > 5 for n in self.stages):
            raise ValueError("Expected one to five blocks")


CLOCKS = {
    "quarter": (5, 3, 1),
    "double": (4, 2),
    "mixed": (5, 3, 1, 4, 2, 4, 2, 4, 2),
    "finish": (4, 2, 4, 2, 4, 2, 5, 3, 1),
    "simple": (2,),
    "rolling": (5, 5, 3, 4, 2, 4, 2, 4, 2),
}
TRIALS = {
    k + suffix: Interval(v, predict)
    for k, v in CLOCKS.items()
    for suffix, predict in (("", True), ("_raw", False))
}


def bridge(model, x, old, recent, first, seen):
    """Predict the unobserved intermediate representation from applied controls."""
    h = torch.as_tensor(history(recent), device=x.device)
    block = torch.as_tensor(history(first), device=x.device)
    mark = torch.full_like(x[:, :1], float(seen))
    m = model.observe(x, old, h, mark)
    return model.predict(x, m, block)


def route_midpoint(field, carry, moves):
    """Advance the visible marker using its calibrated pixel response."""
    if carry is None:
        return None
    k, q, factor = carry
    step = moves.sum(0) @ field.kernel[k]
    return k, q + factor * ((SIZE - 1) / 2) * step, factor


class Ten:
    step = 10

    def __init__(self, path, device, spec):
        actor = proposed(path, device, "prior_focus")
        # The underlying model indexes its clock every five actions. The caller
        # only reaches even indices, so the next phase starts two blocks later.
        clock = tuple(n for k in spec.stages for n in (k, max(1, k - 1)))
        actor.rule = replace(actor.rule, horizons=clock)
        actor.meta["rule"]["horizons"] = list(clock)
        actor.meta["extension"]["schedule"] = list(clock)
        self.actor = actor
        self.device = actor.device
        self.spec = spec
        self.meta = dict(
            actor.meta,
            model="Unified with ten-command observations",
            commit=10,
            midpoint="predicted" if spec.predict else "previous",
            phases=list(spec.stages),
            padding="zero after a final five-action plan",
        )

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        if any(m is not None and m[0] % self.step for m in memory):
            raise ValueError("Whole ten-command blocks required")
        plan, updates = self.actor.recurrent(obs, memory)
        n, _, width = plan.shape
        used = np.zeros((n, self.step, width), np.float32)
        length = min(plan.shape[1], self.step)
        used[:, :length] = plan[:, :length]
        if self.spec.predict:
            now = torch.stack([u[1] for u in updates])
            old = torch.stack([m[1] for m in memory]) if obs.replan else now
            proxy = bridge(self.actor.net, now, old, obs.history, used[:, :5], obs.replan)
            early = history(used[:, :5])
        result = []
        for j, (t, x, suffix, carry) in enumerate(updates):
            if self.spec.predict:
                x = proxy[j].clone()
                carry = route_midpoint(self.actor.field, carry, early[j])
            result.append((t + 5, x, suffix[5:].clone(), carry))
        return used, result


def build(path, device, method):
    return Ten(path, device, TRIALS[method])
