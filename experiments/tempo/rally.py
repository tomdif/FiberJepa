"""A proposal field conditioned on preferred arrival and predicted visual subgoals.

The action model starts from the existing inverse flow. Each denoising
step predicts a short sequence of frozen contact codes. The codes enter
the action velocity through an initially zero residual connection.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from experiments.transfer.records import require
from fiber.tempo.features import axes, encode
from fiber.tempo.model import Inverse, load

from .tournament import FILES, H

OFFSETS = (3, 6, 9)
DIMS = len(OFFSETS) * 32
OUT = Path("models/rally")


def desire(x, g, fastest=1.0, timely=1.0):
    """Request a fast route. Reflection sign is needed for signed contact codes."""
    sign = axes(x, g)[1][..., 1:]
    return torch.cat((torch.full_like(sign, fastest), torch.full_like(sign, timely), sign), -1)


class Rally(Inverse):
    def __init__(self, features=52, width=256, depth=4):
        super().__init__(features, width, depth)
        self.guide = nn.Linear(3, width, bias=False)
        self.project = nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Linear(192, DIMS))
        self.residual = nn.Linear(DIMS, 2 * H, bias=False)
        nn.init.zeros_(self.guide.weight)
        nn.init.zeros_(self.residual.weight)
        self.fastest = 1.0
        self.timely = 1.0

    def learn(self, condition, z, t):
        phase = t * 3.141593
        clock = torch.cat((t, 1.0 - t, phase.sin(), phase.cos()), -1)
        hidden = condition + self.embed(torch.cat((z, clock), -1))
        # Reuse the original parameter names, including the last linear map.
        for k in range(len(self.net) - 1):
            hidden = self.net[k](hidden)
        future = self.project(hidden)
        return self.net[-1](hidden) + self.residual(future), future

    def velocity(self, condition, z, t):
        return self.learn(condition, z, t)[0]

    def field(self, x, g, boxes):
        request = desire(x, g, self.fastest, self.timely)
        return self.context(encode(x, g, boxes)) + self.guide(request)

    def sample(self, x, g, boxes, noise, n=5):
        from fiber.tempo.features import commands

        condition = self.field(x, g, boxes)[:, None]
        z = noise
        for i in range(n):
            t = torch.full_like(z[..., :1], (i + 0.10) / n)
            z = z + self.velocity(condition, z, t) / n
        basis, mirror = axes(x, g)
        return commands(z.unflatten(-1, (self.steps, 2)), basis[:, None], mirror[:, None]).clamp(
            -1.0, 1.0
        )


def warm(device):
    net = Rally().to(device)
    original = load(Path("models") / FILES[1], device)
    missing, extra = net.load_state_dict(original.state_dict(), strict=False)
    require(
        not extra and all(k.startswith(("guide.", "project.", "residual.")) for k in missing),
        "Original flow changed",
    )
    return net


def restore(tag, seed, device, out=OUT):
    data = torch.load(out / f"{tag}_{seed}.pt", map_location="cpu", weights_only=True)
    require(
        data["step"] == data["steps"] and data["tag"] == tag and data["seed"] == seed, "Weights"
    )
    net = Rally()
    net.load_state_dict(data["model"])
    return net.eval().requires_grad_(False).to(device)
