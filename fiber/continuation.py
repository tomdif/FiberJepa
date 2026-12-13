"""Recovery with more time for a contact and a lag-aware endpoint.

Keep the same global observation model. Extend only the path distribution,
leaving the learned inverse clock within the 25-action training domain.
A single elapsed clock at every decision serves all input streams.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch.nn import functional as F

from .mobility import Guided, Settings
from .receding import CONFIGS, mutations
from .shared.control import select
from .shared.passage import lead, sustain
from .shared.planner import basis, project
from .shared.tracker import gather, load, rescue


@dataclass(frozen=True)
class Retry:
    schedule: tuple[int, ...] = (5, 8)
    start: int = 25
    lag: int = 4
    joint: float = 1.0
    angle: float = 1.35
    effort: float = 0.18
    smooth: float = 0.0
    drift: float = 0.02
    rotate: bool = False
    recipe: str = "medium"

    def __post_init__(self):
        if not self.schedule or min(self.schedule) < 1 or self.start not in (0, 25) or self.lag < 0:
            raise ValueError("Bad schedule")
        if self.start and self.schedule[0] != 5:
            raise ValueError("First interval must match the training clock")


BASE = Retry()
TRIALS = {
    "long": BASE,
    "longer": replace(BASE, schedule=(5, 10)),
    "longest": replace(BASE, schedule=(5, 12)),
    "middle": replace(BASE, schedule=(5, 7)),
    "short": replace(BASE, schedule=(5,)),
    "extended": replace(BASE, schedule=(9,), start=0),
    "later": replace(BASE, schedule=(5, 8), lag=0),
    "instant": replace(BASE, schedule=(5,), start=0),
    "tandem": replace(BASE, schedule=(5, 8), joint=2.0, angle=0.6),
    "softer": replace(BASE, schedule=(5, 8), effort=0.7, smooth=0.3),
    "free": replace(BASE, schedule=(5, 8), effort=0.01, drift=0.001),
}


def remaining(cfg, elapsed):
    gap = (elapsed // 5) % sum(cfg.schedule)
    for count in cfg.schedule:
        if gap < count:
            return count - gap
        gap -= count
    raise ValueError("Clock")


def predicted_displacement(view, h, u):
    """Sum the learned three-tap response without constructing a rollout."""
    b, n, t, d = u.shape
    if t < 2:
        raise ValueError("Two previous steps required")
    k0, k1, k2 = view.kernel.reshape(b, 3, d, 2).unbind(1)
    delta = u.sum(-2) @ (k0 + k1 + k2)
    delta += (h[:, None, -1] - u[:, :, -1]) @ k1
    delta += (h[:, None, -2:].sum(-2) - u[:, :, -2:].sum(-2)) @ k2
    return delta


def align(view, h, u, passes):
    """Damped endpoint correction subject to the same command bound."""
    target = (view.goal - view.state)[:, None, :2]
    for _ in range(passes):
        gap = target - predicted_displacement(view, h, u)
        change = (gap @ view.back) / u.size(-2)
        u = (u + change[:, :, None]).clamp(-1, 1)
    return u


class Longer(Guided):
    def __init__(self, model, device, info, mobility, cfg):
        super().__init__(model, device, CONFIGS[cfg.recipe], info, mobility, Settings())
        self.recovery = cfg
        self.meta["recovery"] = {**asdict(cfg), "schedule": list(cfg.schedule)}
        for k in range(6, max(cfg.schedule) + 1):
            self.initial[k] = basis(5 * k, self.rule.bends, device)
            self.noises[k] = mutations(5 * k, self.recipe, device)

    def evaluate(self, view, h, base, u):
        cfg = self.recovery
        future = self.lens.forecast(view, h, u)
        diff = future - view.goal[:, None]
        size = view.context[:, :1].clamp(0.07, 0.5)
        tip = diff[..., :2].square().sum(-1)
        body = diff[..., 2:4].square().sum(-1)
        turn = diff[..., 4:6].square().sum(-1)
        target = (cfg.joint * tip + body) / size.square() + cfg.angle * view.turn[:, None] * turn
        cost = cfg.effort * (u.square() + 6 * F.relu(u.abs() - 0.56).square()).mean((-2, -1))
        cost = cost + cfg.drift * (u - base[:, None]).square().mean((-1, -2))
        if cfg.smooth:
            cost = cost + cfg.smooth * u.diff(dim=-2).square().mean((-2, -1))
        return target + cost

    def improve(self, view, h, base, bank, noise):
        cfg = self.recovery
        total = base[:, None].sum(-2, keepdim=True)
        if cfg.lag:
            bank = align(view, h, bank, cfg.lag)
        cost = self.evaluate(view, h, base, bank)
        for step in noise.unbind():
            chosen = cost.argsort(dim=1, stable=True)[:, : self.recipe.elite]
            elite = gather(bank, chosen)
            proposals = elite[:, self.parents] + step[None]
            if cfg.lag:
                u = align(view, h, proposals.clamp(-1, 1), cfg.lag)
            else:
                u = project(proposals, total)
            values = self.evaluate(view, h, base, u)
            bank = torch.cat((elite, u), 1)
            cost = torch.cat((cost.gather(1, chosen), values), 1)
        return select(bank, cost, 0.0)

    def decide(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
        cfg = self.recovery
        if elapsed < cfg.start:
            return super().decide(x, g, h, m, view, elapsed, prior, previous, guide)
        count = remaining(cfg, elapsed)
        rule = self.rule
        short = rule.horizons[(elapsed // 5) % len(rule.horizons)]
        base, _ = self.net.path(x, g, m, short)
        measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
        base = lead(x, m, base, view.active, self.net, rule, elapsed)
        base = sustain(base, h, rule, elapsed, measured, view.active)
        base = self.lens.adjust(view, h, base, rule.correct)
        if guide is not None:
            base = guide(base)
        # Preserve the inverse proposal and its first action block for
        # observations with little evidence of contact dynamics.
        carry = F.pad(base, (0, 0, 0, count * 5 - base.size(-2)))
        # Resample cumulative effort instead of stretching the amplitude.
        path = F.pad(base.cumsum(1), (0, 0, 1, 0))
        times = F.interpolate(
            path.transpose(1, 2), size=count * 5 + 1, mode="linear", align_corners=True
        )
        scaled = times.transpose(1, 2).diff(dim=1).clamp(-1, 1)
        calibrated = align(view, h, scaled[:, None], cfg.lag).squeeze(1) if cfg.lag else scaled
        bank = self.bank(x, g, m, view, calibrated, prior)
        top = self.improve(view, h, calibrated, bank, self.noises[count])
        plan = torch.lerp(carry, top, view.active[:, None, None])
        return rescue(view, plan, elapsed)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    info["calibration"] = packet["calibration"]
    return Longer(model, device, info, packet["mobility"], TRIALS[name])
