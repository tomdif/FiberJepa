"""Development study of retry behavior for the same learned proposal model.

The ordinary episode clock lasts 25 commands. An unresolved observation
can trigger a broader set of candidate paths or a longer time to complete
a turn. Only the elapsed commands, images and previous controls are inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch.nn import functional as F

from .learned_paths import TRIALS as PRIORS
from .learned_paths import Proposed
from .path_prior import PathPrior
from .receding import mutations
from .shared.passage import lead, sustain
from .shared.planner import basis, project
from .shared.tracker import load, rescue


@dataclass(frozen=True)
class Retry:
    after: int = 50
    extra: int = 3
    spread: float = 1.0
    lower: float = 0.7
    rotate: bool = True
    reset: bool = False

    def __post_init__(self):
        if self.after < 25 or self.after % 25 or not 0 <= self.extra <= 5 or self.spread <= 0:
            raise ValueError("Retry schedule")


DEFAULT = Retry()
TRIALS = {
    "widen": DEFAULT,
    "extend": replace(DEFAULT, spread=0.65, rotate=False),
    "linger": replace(DEFAULT, extra=2, spread=0.8),
    "touch": replace(DEFAULT, extra=0, spread=1.0, after=25),
    "vary": replace(DEFAULT, extra=0, spread=0.8, after=25, lower=1.5),
    "spread": replace(DEFAULT, extra=0, spread=1.3, after=25),
    "same": replace(DEFAULT, extra=0, spread=0.65, rotate=False),
    "turn": replace(DEFAULT, extra=3, spread=0.8, lower=1.2, reset=True),
    "patient": replace(DEFAULT, extra=2, spread=1.05, lower=1.5, reset=True),
}


class Flexible(Proposed):
    def __init__(self, model, device, info, mobility, prior, cfg):
        super().__init__(model, device, info, mobility, prior, PRIORS["prior_focus"])
        self.update = cfg
        self.meta["retry"] = asdict(cfg)
        for k in range(6, 6 + cfg.extra):
            self.initial[k] = basis(5 * k, self.rule.bends, device)
            self.noises[k] = mutations(5 * k, self.recipe, device)
        self.second = {
            k: torch.linspace(
                max(10, k * 5 * cfg.lower),
                min(75, max(10, k * 15)),
                self.sampling.samples,
                device=device,
            )
            for k in range(1, 6 + cfg.extra)
        }
        g = torch.Generator().manual_seed(7206531)
        self.changed = torch.randn((6, *self.draw.shape), generator=g).to(device) * cfg.spread
        self.changed[:, 0] = 0

    def refine_bank(self, x, g, h, m, view, base, previous, cycle):
        sampling = self.sampling
        k = base.size(1) // 5
        bank = self.bank(x, g, m, view, base, None if self.update.reset else previous)
        draw = self.changed[cycle % 6] if self.update.rotate else self.draw
        extra = self.prior.sample(view, h, k * 5, draw, self.second[k], sampling.steps)
        mapping = view.kernel.reshape(len(x), 3, 5, 2).sum(1)
        neutral = base - ((base - base.mean(1, keepdim=True)) @ mapping) @ view.back
        group = project(extra + neutral[:, None], base[:, None].sum(-2, keepdim=True))
        return torch.cat((bank[:, : -sampling.samples], group), 1)

    def decide(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
        cfg = self.update
        if elapsed < cfg.after:
            return super().decide(x, g, h, m, view, elapsed, prior, previous, guide)
        cycle, tick = divmod((elapsed - cfg.after) // 5, 5 + cfg.extra)
        k = 5 + cfg.extra - tick
        short = 5 - (elapsed // 5) % 5
        base, _ = self.net.path(x, g, m, short)
        measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
        base = lead(x, m, base, view.active, self.net, self.rule, elapsed)
        base = sustain(base, h, self.rule, elapsed, measured, view.active)
        base = self.lens.adjust(view, h, base, self.rule.correct)
        if guide is not None:
            base = guide(base)
        if k == short:
            carry = scaled = base
        else:
            carry = F.pad(base, (0, 0, 0, k * 5 - base.size(1)))
            positions = F.pad(base.cumsum(1), (0, 0, 1, 0))
            scaled = (
                F.interpolate(
                    positions.transpose(1, 2), size=k * 5 + 1, mode="linear", align_corners=True
                )
                .transpose(1, 2)
                .diff(dim=1)
                .clamp(-1, 1)
            )
        bank = self.refine_bank(x, g, h, m, view, scaled, prior, cycle)
        best = self.refine(x, g, h, m, view, scaled, bank, self.noises[k])
        return rescue(view, torch.lerp(carry, best, view.active[:, None, None]), elapsed)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    cfg = dict(packet["prior_spec"])
    cfg["loss"] = [list(v) for v in cfg["loss"]]
    prior = PathPrior(**cfg["config"])
    prior.load_state_dict(packet["path_prior"], strict=True)
    info.update(calibration=packet["calibration"], prior_spec=cfg)
    return Flexible(model, device, info, packet["mobility"], prior, TRIALS[name])
