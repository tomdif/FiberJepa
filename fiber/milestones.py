"""Experimental image subgoals for long contact paths.

Only high-confidence displacements and turns beyond the selected scale
shift the current waypoint. For smaller errors the original goal is restored.
The endpoint constraint applies to the new waypoint for an entire search.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .mobility import Guided, Settings
from .receding import CONFIGS
from .shared.lens import unit
from .shared.parts import conjugate, product
from .shared.roles import unit_angle
from .shared.tracker import load


@dataclass(frozen=True)
class Waypoint:
    span: float = 2.0
    progress: float = 0.75
    mix: float = 0.75
    turn: float = 1.15
    orbit: float = 0.5
    begin: int = 0
    rest: int = 5
    recipe: str = "medium"


TRIALS = {
    "part": Waypoint(),
    "half": Waypoint(progress=0.50, span=1.5),
    "release": Waypoint(progress=1.0, mix=1.0),
    "swing": Waypoint(progress=0.62, span=1.7, orbit=1.1, turn=1.5),
    "defer": Waypoint(progress=0.65, begin=25),
    "orbit": Waypoint(progress=1.0, span=1.15, orbit=1.4, turn=1.2),
    "twist": Waypoint(progress=0.57, span=2.1, turn=1.8, mix=0.0),
}


def next_goal(view, cfg):
    a, p, r = view.state.chunk(3, -1)
    g, q, s = view.goal.chunk(3, -1)
    rotation = product(s, conjugate(r))
    angle = torch.atan2(rotation[:, 1:2], rotation[:, :1])
    size = view.context[:, :1].clamp(0.07, 0.5)
    distance = (p - q).norm(dim=-1, keepdim=True) / size
    strain = distance + cfg.turn * angle.abs() * view.turn[:, None]
    amount = ((strain - cfg.span) * 1.5).clamp(0, 1) * view.active[:, None]
    progress = 1 - (1 - cfg.progress) * amount
    arc = angle * progress
    turn = unit_angle(arc.squeeze(-1))
    middle = p + (q - p) * progress
    # Associate the controlled point with the nearest point of the moving
    # region, then swing that offset along the proposed intermediate arc.
    start = unit(a - p)
    behind = unit(p - q)
    heading = unit(start + behind * distance.clamp(max=1.5))
    aim = middle + cfg.orbit * size * product(heading, turn)
    location = torch.lerp(g, aim, cfg.mix * amount)
    pose = torch.cat((location, middle, product(turn, r)), dim=-1)
    return torch.where(amount > 0, pose, view.goal)


class Intermediate(Guided):
    def __init__(self, model, device, info, mobility, waypoint):
        super().__init__(model, device, CONFIGS[waypoint.recipe], info, mobility, Settings())
        self.waypoint = waypoint
        self.meta.update(waypoint=asdict(waypoint))

    def decide(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
        limits = self.waypoint
        if elapsed >= limits.begin and elapsed // 5 % (2 * limits.rest) < limits.rest:
            view = view._replace(goal=next_goal(view, limits))
        return super().decide(x, g, h, m, view, elapsed, prior, previous, guide)


def build(path, device, name):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    model, info = load(path)
    info["calibration"] = packet["calibration"]
    return Intermediate(model, device, info, packet["mobility"], TRIALS[name])
