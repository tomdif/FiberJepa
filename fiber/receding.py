"""Experimental extra planning after a failed approach.

Reuses the released model without training. Keep the original first cycle
when requested. Subsequent planning can preserve several proposed contact
sequences and make a succession of smaller, bounded perturbations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch

from .shared.control import select
from .shared.passage import Passage, lead, sustain
from .shared.planner import project
from .shared.policy import PRIMARY
from .shared.tracker import gather, load, rescue


@dataclass(frozen=True)
class Options:
    start: int = 25
    routes: int = 208
    rounds: int = 5
    width: int = 256
    elite: int = 16
    drift: float = 1.0
    image: float = 0.15
    angle: float = 1.0
    bias: float = 0.2
    amplitude: float = 0.28
    schedule: tuple[int, ...] = (5, 4, 3, 2, 1)

    def __post_init__(self):
        if (
            self.start < 0
            or self.start % 5
            or self.routes < 1
            or self.rounds < 1
            or self.width < self.elite
            or not 1 <= self.elite <= 49 + self.routes
            or self.amplitude <= 0
        ):
            raise ValueError("Search budget")


LARGE = Options()
LOW = replace(LARGE, drift=0.25, image=0.08, angle=1.8, bias=0.1)
CONFIGS = {
    "large": LARGE,
    "relaxed": LOW,
    "continuous": replace(LOW, start=0),
    "spread": replace(LOW, amplitude=0.45),
    "persistent": replace(LOW, schedule=(5, 5, 4, 3, 2, 1)),
    "tight": replace(LOW, routes=80, rounds=3, width=64, elite=8),
    "fair": replace(LOW, start=0, routes=80, rounds=3, width=32, elite=8),
    "once": replace(LOW, start=0, routes=80, rounds=1, width=96, elite=8),
    "medium": replace(LOW, start=0, routes=80, rounds=4, width=128, elite=12),
    "original": replace(LARGE, start=0),
    "lean": replace(LOW, start=0, routes=80, rounds=3, width=64, elite=8),
    "freeform": replace(LOW, start=0, schedule=(5, 5, 4, 3, 2, 1), width=128, routes=80),
}


MEDIUM = CONFIGS["medium"]
CONFIGS.update(
    shorter=replace(MEDIUM, schedule=(4, 3, 2, 1)),
    every=replace(MEDIUM, schedule=(3, 2, 1)),
    taper=replace(MEDIUM, schedule=(5, 4, 3, 2, 1, 4, 3, 2, 1)),
    compact=replace(MEDIUM, schedule=(5, 4, 3, 2, 1, 4, 3, 2, 1, 3, 2, 1)),
    lively=replace(MEDIUM, amplitude=0.42),
    orient=replace(MEDIUM, angle=4.0),
    aligned=replace(MEDIUM, drift=0.05, image=0.02, angle=3.0),
    damped=replace(MEDIUM, drift=0.7, image=0.2, angle=2.0),
)


def mutations(n, cfg, device):
    rng = torch.Generator().manual_seed(348073895 + n)
    t = (torch.arange(n) + 0.5) / n
    freq = torch.arange(1.0, 7.0)
    basis = torch.cos(torch.pi * t[:, None] * freq)
    shape = (cfg.rounds, cfg.width, len(freq), 5)
    waves = torch.randn(shape, generator=rng) / freq[None, None, :, None] ** 0.7
    offset = basis @ waves
    norm = offset.square().mean((-1, -2), keepdim=True).clamp_min(1e-6).sqrt()
    scale = torch.linspace(1.0, 0.08, cfg.rounds)[:, None]
    parts = torch.arange(cfg.width) // cfg.elite
    mix = (0.06 + 1.4 * (parts / parts.max().clamp_min(1)).square())[None]
    return ((offset / norm) * (cfg.amplitude * scale * mix)[..., None, None]).to(device)


class Refine(Passage):
    def __init__(self, model, device, recipe, info=None):
        rule = replace(
            PRIMARY,
            approach=recipe.routes,
            again=0,
            drift=recipe.drift,
            image=recipe.image,
            keep_angle=recipe.angle,
            local_bias=recipe.bias,
            horizons=recipe.schedule,
        )
        super().__init__(model, device, rule, info)
        self.phase = Passage(model, device, PRIMARY, info)
        self.recipe = recipe
        self.meta.update(
            model="Shared, successive refinement",
            extension={**asdict(recipe), "schedule": list(recipe.schedule)},
            initial=self.phase.meta["rule"],
            initial_forecasts=225,
            forecasts=rule.size() + recipe.width * recipe.rounds,
        )
        self.noises = {k: mutations(k * 5, recipe, device) for k in set(rule.horizons)}
        self.parents = torch.arange(recipe.width, device=device) % recipe.elite

    def refine(self, x, g, h, m, view, base, bank, noise):
        cfg = self.recipe
        scores = self.score(x, g, h, m, view, base, bank)
        total = base[:, None].sum(-2, keepdim=True)
        for step in noise.unbind(0):
            chosen = scores.argsort(dim=1, stable=True)[:, : cfg.elite]
            retained = gather(bank, chosen)
            keep = scores.gather(1, chosen)
            proposals = retained[:, self.parents] + step[None]
            new = project(proposals, total)
            values = self.score(x, g, h, m, view, base, new)
            bank = torch.cat((retained, new), 1)
            scores = torch.cat((keep, values), 1)
        return select(bank, scores, 0.0)

    def decide(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
        r = self.recipe
        if elapsed < r.start:
            return self.phase.decide(x, g, h, m, view, elapsed, prior, previous)
        cfg = self.rule
        count = cfg.horizons[((elapsed - r.start) // 5) % len(cfg.horizons)]
        base, _ = self.net.path(x, g, m, count)
        measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
        base = lead(x, m, base, view.active, self.net, cfg, elapsed)
        base = sustain(base, h, cfg, elapsed, measured, view.active)
        base = self.lens.adjust(view, h, base, cfg.correct)
        if guide is not None:
            base = guide(base)
        bank = self.bank(x, g, m, view, base, prior)
        top = self.refine(x, g, h, m, view, base, bank, self.noises[count])
        return rescue(view, torch.lerp(base, top, view.active[:, None, None]), elapsed)


def build(path, device, name):
    model, info = load(path)
    return Refine(model, device, CONFIGS[name], info)
