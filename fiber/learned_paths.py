"""Explore paths from the same conditional prior in every environment.

The inverse model sets endpoints. A shared visual-motion head proposes
deviations and the original two forecasts choose among the candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch

from .mobility import Guided, Settings
from .path_prior import PathPrior
from .receding import CONFIGS
from .shared.passage import lead, sustain
from .shared.planner import project
from .shared.tracker import load, rescue


@dataclass(frozen=True)
class Sampling:
    recipe: str = "medium"
    samples: int = 64
    temperature: float = 1.0
    steps: int = 6
    lower: float = 0.7
    upper: float = 3.0
    delayed: bool = False

    def __post_init__(self):
        if self.samples < 0 or self.samples > CONFIGS[self.recipe].routes or self.steps < 1:
            raise ValueError("Path budget")
        if not 0 < self.lower <= self.upper or self.temperature < 0:
            raise ValueError("Path distribution")


BASE = Sampling()
WIDE = replace(BASE, recipe="continuous", samples=176)
TRIALS = {
    "prior": BASE,
    "no_prior_225": replace(BASE, recipe="once", samples=0),
    "no_prior_641": replace(BASE, samples=0),
    "no_prior_wide": replace(WIDE, samples=0),
    "prior_close": replace(BASE, recipe="once", temperature=0.65),
    "prior_full": replace(BASE, recipe="once", samples=80, temperature=0.8),
    "prior_narrow": replace(BASE, recipe="once", samples=32, temperature=0.8),
    "prior_third": replace(BASE, recipe="fair", temperature=0.7),
    "prior_soft": replace(BASE, samples=80, temperature=0.5),
    "prior_slow": replace(BASE, samples=64, temperature=0.85, lower=1.5, upper=3.0),
    "prior_diverse": replace(WIDE, samples=104, temperature=0.7),
    "prior_tight": replace(BASE, recipe="once", temperature=0.7, lower=1, upper=1.6),
    "prior_wide": WIDE,
    "prior_half": replace(BASE, samples=40),
    "prior_mix": replace(WIDE, samples=104),
    "prior_focus": replace(BASE, temperature=0.65),
    "prior_fair": replace(BASE, recipe="once"),
    "prior_direct": replace(BASE, lower=1.0, upper=1.0),
    "prior_late": replace(BASE, delayed=True),
    "prior_shift": replace(WIDE, delayed=True),
    "prior_weight": replace(WIDE, temperature=0.72, steps=10),
    "prior_more": replace(BASE, temperature=1.4),
    "prior_exact": replace(BASE, lower=1.0, upper=1.5, samples=80),
}


def noise(n, k):
    g = torch.Generator().manual_seed(63268812)
    x = torch.randn((n, k, 2), generator=g)
    if n:
        x[0] = 0
    return x


class Proposed(Guided):
    def __init__(self, model, device, info, mobility, prior, sampling):
        super().__init__(model, device, CONFIGS[sampling.recipe], info, mobility, Settings())
        self.sampling = sampling
        self.prior = prior.to(device).requires_grad_(False).eval()
        self.draw = noise(sampling.samples, prior.k).to(device) * sampling.temperature
        self.lengths = {
            k: torch.linspace(
                max(10, k * 5 * sampling.lower),
                min(75, max(10, k * 5 * sampling.upper)),
                sampling.samples,
                device=device,
            )
            for k in range(1, 6)
        }
        self.meta.update(model="Shared, learned image paths", sampling=asdict(sampling))
        self.meta["parameters"] += sum(p.numel() for p in prior.parameters())
        self.meta["updates"] += info["prior_spec"]["steps"]

    def choices(self, x, g, h, m, view, base, previous):
        cfg = self.sampling
        bank = self.bank(x, g, m, view, base, previous)
        if not cfg.samples:
            return bank
        n = base.size(1)
        extra = self.prior.sample(view, h, n, self.draw, self.lengths[n // 5], cfg.steps)
        total = base[:, None].sum(-2, keepdim=True)
        # Avoid a duplicate inverse trajectory on visible axes. Retain
        # command variation projected onto the unobserved axes.
        mapping = view.kernel.reshape(len(x), 3, 5, 2).sum(1)
        centered = base - base.mean(1, keepdim=True)
        neutral = base - (centered @ mapping) @ view.back
        added = project(extra + neutral[:, None], total)
        return torch.cat((bank[:, : -cfg.samples], added), 1)

    def decide(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
        cfg = self.rule
        count = cfg.horizons[(elapsed // 5) % len(cfg.horizons)]
        base, _ = self.net.path(x, g, m, count)
        measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
        base = lead(x, m, base, view.active, self.net, cfg, elapsed)
        base = sustain(base, h, cfg, elapsed, measured, view.active)
        base = self.lens.adjust(view, h, base, cfg.correct)
        if guide is not None:
            base = guide(base)
        if self.sampling.delayed and elapsed < 25:
            # Use the frozen controller's first search while keeping routes.
            original = self.phase.decide(x, g, h, m, view, elapsed, prior, previous)
            unguided, _ = self.net.path(x, g, m, count)
            unguided = self.lens.adjust(view, h, unguided, cfg.correct)
            return (original + (base - unguided)).clamp(-1, 1)
        bank = self.choices(x, g, h, m, view, base, prior)
        top = self.refine(x, g, h, m, view, base, bank, self.noises[count])
        return rescue(view, torch.lerp(base, top, view.active[:, None, None]), elapsed)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    cfg = dict(packet["prior_spec"])
    cfg["loss"] = [list(v) for v in cfg["loss"]]
    if cfg["seed"] != info["seed"] or cfg["steps"] != 18000:
        raise ValueError("Use the completed path fit for this seed")
    prior = PathPrior(**cfg["config"])
    prior.load_state_dict(packet["path_prior"], strict=True)
    info.update(calibration=packet["calibration"], prior_spec=cfg)
    return Proposed(model, device, info, packet["mobility"], prior, TRIALS[name])
