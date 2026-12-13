"""Search-effort probes on development problems only.

The compact variants replace some of Tempo's 384 forecasts. The expanded
variants use 1,152 and must be compared separately. All use the same learned
contact predictor and deadline score. No simulator enters these proposals.
"""

from __future__ import annotations

import torch

from fiber.pro.search import pick
from fiber.tempo.search import TempoSearch

from .racing import slope_search


def frontier(samples, base, predicted, x):
    """Saturate only the fastest axis on the way to the first predicted contact.

    Spread the remaining displacement evenly over the slower axis. One
    family continues straight to the first planned contact. Another preserves
    part of the original path to allow moving around the object.
    """
    moved = (predicted[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1) > 1.0
    first = torch.where(moved.any(-1), moved.int().argmax(-1), 0)
    t = torch.arange(base.shape[-2], device=x.device)
    prefix = (t < first[..., None])[..., None]
    disp = (base * prefix).sum(-2, keepdim=True)
    top = disp.abs().amax(-1, keepdim=True).clamp_min(1.0e-6)
    line = disp / top
    p = (samples[..., 0] * 0.8 + 0.2)[..., None, None]
    # Preserve the 14-slot tensor. Moving contact earlier allows more
    # of the remaining plan to be used before the deadline.
    advance = ((first[..., None, None] - top).clamp_min(0) * p).squeeze(-1)
    duration = first[..., None, None] - advance[..., None]
    wt = (duration - t[:, None]).clamp(0.0, 1.0)
    line = line * top / duration.clamp_min(1e-6)
    # Interpolate the integral of the command sequence at the new times.
    cum = torch.nn.functional.pad(base.cumsum(-2), (0, 0, 1, 0))
    time = (t + 1.0 + advance).clamp_max(base.shape[-2])
    j = time.long()
    left = cum.gather(2, j[..., None].expand(-1, -1, -1, 2))
    right = cum.gather(2, (j + 1).clamp_max(base.shape[-2])[..., None].expand(-1, -1, -1, 2))
    values = torch.lerp(left, right, (time - j)[..., None])
    done = torch.where(time[..., None] >= first[..., None, None], values, (wt * line).cumsum(-2))
    straight = torch.diff(done, dim=-2, prepend=torch.zeros_like(done[:, :, :1]))
    bend = (samples[..., 1] * 1.5).clamp_max(1)[..., None, None]
    return torch.lerp(base, straight, bend).clamp(-1, 1)


class Refine(TempoSearch):
    def __init__(self, original, mode):
        super().__init__(original.m, original.flow, original.critic)
        self.mode = mode
        self.options = {"branch", "broad"}
        if mode == "slope_smooth":
            self.options.add("coast")

    def step(self, x, g, proposals, scale):
        scores = self.cost(x, g, proposals, scale)
        best = scores.topk(self.keep, 1, largest=False)
        states = pick(self.predicted.view(len(x), self.n, self.h, -1), best.indices)
        return pick(proposals, best.indices), best.values[:, 0], states

    def __call__(self, x, g, warm, scale):
        if self.mode == "wide":
            runs = [super(Refine, self).__call__(x, g, warm, scale) for _ in range(3)]
            plans = torch.stack([r[0] for r in runs], 1)
            value = torch.stack([r[1] for r in runs], 1)
            best = value.argmin(1)
            u = plans.gather(1, best[:, None, None, None, None].expand(-1, 1, self.keep, self.h, 2))
            return u[:, 0], value.amin(-1)
        a = self.approach(x, g, 144)
        start = self.perturb(warm, 48, self.jitter * 1.4)
        plans = torch.cat([a, start], 1)
        if self.mode in ("slope_raw", "slope_smooth"):
            return slope_search(self, x, g, plans, scale)
        parent, value, path = self.step(x, g, plans, scale)
        for i in range(5 if self.mode in ("deep", "repeat", "hybrid") else 1):
            jitter = self.jitter * (1 if self.mode == "repeat" else 0.59**i)
            new = self.perturb(parent, self.n, jitter)
            if not i or self.mode == "repeat":
                if i:
                    self.samples = torch.rand_like(self.samples)
                new = self.split(x, g, parent, path, new)
            if self.mode in ("frontier", "hybrid") and not i:
                fast = frontier(
                    self.samples[:, :64], parent.repeat(1, 8, 1, 1), path.repeat(1, 8, 1, 1), x
                )
                new = torch.cat([new[:, :8], fast, new[:, 72:]], 1)
            if self.mode == "hybrid" and i:
                n = self.n - self.keep
                basis = (parent - parent.mean(1, keepdim=True)).flatten(-2)
                r = torch.randn(len(x), n, self.keep, device=x.device)
                offsets = ((r @ basis) * (0.85 / self.keep**0.5)).unflatten(-1, (self.h, 2))
                new = torch.cat([parent, (new[:, self.keep :] + offsets).clamp(-1, 1)], 1)
            parent, value, path = self.step(x, g, new, scale)
        return parent, value
