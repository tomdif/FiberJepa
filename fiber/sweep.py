"""Curved alternatives on a moving appearance region.

A straight chord can cut through the region during a large turn. Sample
motions wrapped around it, with lead-in and exit segments. Every path is
returned to the action sum requested by the shared inverse controller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .mobility import Guided, Settings
from .receding import CONFIGS
from .shared.lens import unit
from .shared.parts import conjugate, product
from .shared.passage import approaches, interpolate
from .shared.planner import project
from .shared.roles import unit_angle
from .shared.tracker import load


@dataclass(frozen=True)
class Arc:
    count: int = 40
    lines: int = 40
    parts: int = 5
    radius: float = 1.7
    slip: float = 0.9
    direction: float = 1.1
    approach: float = 1.25
    departure: float = 1.15
    alternate: float = 0.18
    recipe: str = "medium"

    def __post_init__(self):
        if (
            self.count < 1
            or self.lines < 0
            or self.count + self.lines != CONFIGS[self.recipe].routes
        ):
            raise ValueError("Budget")
        if self.parts < 2 or self.radius <= 0 or self.slip < 0 or not 0 <= self.alternate <= 1:
            raise ValueError("Geometry")


TRIALS = {
    "curve": Arc(),
    "around": Arc(count=80, lines=0),
    "curve_big": Arc(count=128, lines=80, recipe="continuous"),
    "close": Arc(count=60, lines=20, radius=1.05, direction=1.3),
    "outward": Arc(count=60, lines=20, radius=2.0, slip=0.4, direction=1.25, departure=2.2),
    "wrapped": Arc(count=64, lines=16, parts=8, alternate=0.35, direction=1.5, slip=1.0),
    "wrap_small": Arc(count=40, lines=40, parts=4, direction=0.8, alternate=0.0),
    "thorough": Arc(count=176, lines=32, parts=7, recipe="continuous", radius=1.4, alternate=0.10),
}


def samples(count):
    return torch.quasirandom.SobolEngine(13, scramble=True, seed=493573).draw(count)


def curved(view, base, random, cfg):
    _, n, d = base.shape
    a, p, r = [z[:, None, :] for z in view.state.chunk(3, -1)]
    g, q, s = [z[:, None, :] for z in view.goal.chunk(3, -1)]
    radius = view.context[:, None, :1]
    phase, size, depth, turn, drag, rotate, bend, reach, slide, speed, lead, exit_, reverse = (
        random[None, :, :, None].unbind(2)
    )
    delta = product(s, conjugate(r))
    theta = torch.atan2(delta[..., 1:2], delta[..., :1])
    theta = torch.where(
        (reverse < cfg.alternate) & (theta.abs() > 1.6), theta - 2 * torch.pi * theta.sign(), theta
    )
    angle = theta * (0.44 + turn * cfg.direction)
    behind = unit(p - q)
    offset = torch.where((rotate < 0.5) & (behind.norm(dim=-1, keepdim=True) > 0.1), behind, r)
    offset = product(offset, unit_angle(2 * torch.pi * phase.squeeze(-1)))
    arm = offset * radius * (0.24 + cfg.radius * size)
    # Interpolate a local point while its reference frame is turning.
    t = torch.linspace(0.0, 1.0, cfg.parts + 1, device=base.device, dtype=base.dtype)
    w = t.view(1, 1, -1, 1)
    arc = product(arm[..., None, :], unit_angle(angle * t))
    pressure = (depth - 0.65) * cfg.slip
    change = (1 + w * pressure[..., None, :]) * arc
    slide_dir = unit(q - p) * radius * (drag - 0.5) * 1.8
    center = p[..., None, :] + w * (q - p + slide_dir)[..., None, :]
    inner = center + change
    begin, end = inner[..., 0, :], inner[..., -1, :]
    before = begin - a
    after = g - end

    def left(v):
        return torch.stack((-v[..., 1], v[..., 0]), -1)

    via = (
        a
        + 0.57 * before
        + left(unit(before)) * radius * cfg.approach * (bend - 0.5) * 3.3 * (reach > 0.3)
    )
    finish = (
        end
        + 0.40 * after
        + left(unit(after)) * radius * cfg.departure * (slide - 0.5) * 3.3 * (reach < 0.75)
    )
    ends = (a.expand_as(begin), g.expand_as(end))
    points = torch.cat(
        (torch.stack((ends[0], via), -2), inner, torch.stack((finish, ends[1]), -2)), -2
    )
    rel = (points - ends[0][..., None, :]) @ view.back[:, None]
    lengths = rel.diff(dim=-2).abs().amax(-1)
    pace = torch.cat(
        (
            (0.65 + lead * 0.85).expand(-1, -1, 2),
            (0.48 + speed * 1.0).expand(-1, -1, cfg.parts),
            (0.5 + exit_ * 1.0).expand(-1, -1, 2),
        ),
        -1,
    )
    shares = lengths * pace + 0.16
    knots = shares.cumsum(-1) / shares.sum(-1, keepdim=True)
    times = torch.cat((torch.zeros_like(knots[..., :1]), knots), -1)
    moves = interpolate(rel, times, n)
    kernel = view.kernel.reshape(len(a), 3, d, 2).sum(1)
    neutral = base - (base @ kernel) @ view.back
    return neutral[:, None] + moves


class Swept(Guided):
    def __init__(self, model, device, info, mobility, cfg):
        super().__init__(model, device, CONFIGS[cfg.recipe], info, mobility, Settings())
        self.arc = cfg
        self.draw = samples(cfg.count).to(device)
        self.meta["arcs"] = asdict(cfg)

    def bank(self, x, g, m, view, base, prior):
        cfg = self.arc
        total = base[:, None].sum(-2, keepdim=True)
        initial = self.candidates(x, g, m, view, base)
        if self.rule.reuse and prior is not None and prior.shape == base.shape:
            initial = torch.cat((initial[:, :1], project(prior[:, None], total), initial[:, 2:]), 1)
        options = curved(view, base, self.draw, cfg)
        if cfg.lines:
            direct = approaches(view, base, self.params[: cfg.lines])
            options = torch.cat((direct, options), 1)
        return torch.cat((initial, project(options, total)), 1)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    info["calibration"] = packet["calibration"]
    return Swept(model, device, info, packet["mobility"], TRIALS[name])
