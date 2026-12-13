"""Test a stronger first stop and hysteresis after a visually inferred arrival."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fiber.pro.model import point_command
from fiber.pro.search import error

from .grace import DRAWS, run
from .grace import make as grace

FOLDER = Path("results/tempo-brake")
# Initial reversal multiplier, radius for continued braking, angle, widened entry.
RULES = {
    "reverse": (2.65, 8.25, 0.33, False),
    "margin": (1.0, 8.63, 0.345, False),
    "catch": (2.65, 8.63, 0.345, False),
    "open": (2.65, 8.63, 0.345, True),
    "soft": (1.75, 8.63, 0.345, False),
    "pull": (4.0, 8.63, 0.345, False),
    "taper": (2.65, 8.63, 0.345, False),
    "spin": (2.65, 8.63, 0.345, False),
}


def stop(tag, x, goal, kernel, command, previous, inner):
    """Use the old stopping threshold on approach and a larger one on exit."""
    ratio, radius, angle, enter = RULES[tag]
    distance, yaw = error(x, goal)
    inside = (distance <= radius) & (yaw < angle)
    halt = inner | (inside & (previous | enter))
    brake = point_command(x, x[:, :2], kernel)
    scale = torch.where(previous[:, None], 1.0, ratio)
    if tag in {"taper", "spin"}:
        # With room to spare the usual hold is safer. Increase the
        # first reversal only on the outer 15% of the stopping region.
        edge = torch.maximum(distance / 8.25, yaw / 0.33)
        if tag == "spin":
            # The signed yaw relative to the target and the last
            # measured change of pose have matching signs if the
            # angle error is growing. Leave inward rotation alone.
            sign = x[:, 5] * goal[:, 4] - x[:, 4] * goal[:, 5]
            edge = torch.where(sign * x[:, 14] > 0, yaw / 0.33, 0.0)
        amount = ((edge - 0.85) / 0.15).clamp(0, 1)
        scale = 1.0 + (scale - 1.0) * amount[:, None]
        # Preserve direction while limiting the extra impulse. Never
        # reduce the ordinary hold for an already large command.
        cap = (0.70 / brake.abs().amax(-1, keepdim=True).clamp_min(1.0e-6)).clamp_min(1.0)
        scale = scale.minimum(cap)
    return torch.where(halt[:, None], (brake * scale).clamp(-1, 1), command), halt


class Brake:
    def __init__(self, policy, tag):
        self.base = policy
        self.tag = tag

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self, goal):
        self.base.reset(goal)
        self.previous = torch.zeros(self.n, device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def act(self, rgb):
        p = self.base.policy
        t = p.tick
        u = self.base.act(rgb)
        if t >= 16:
            u, halt = stop(self.tag, p.xyz, p.goal, p.model.kernel, u, self.previous, p.braking)
            widened = halt & ~p.braking
            p.warm.masked_fill_(widened[:, None, None, None], 0)
            p.u, p.braking = u, halt
            self.base.override &= ~halt
        self.previous = p.braking
        return u


def make(tag, fit):
    return Brake(grace("five", fit), tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(RULES))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
