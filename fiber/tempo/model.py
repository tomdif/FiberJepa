"""Neural estimates of remaining steps and inverse action proposals."""

from __future__ import annotations

import torch
from torch import nn

from .features import axes, commands, encode


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return x + 0.40 * self.net(self.norm(x))


class TimeModel(nn.Module):
    """One logit for first entry by each of the next 16 commands."""

    def __init__(self, features, width=160, depth=3, steps=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, width),
            *(Layer(width) for _ in range(depth)),
            nn.LayerNorm(width),
            nn.Linear(width, steps),
        )

    def forward(self, x):
        return self.net(x)


class Inverse(nn.Module):
    """Conditional flow in the approach frame. Sampling requires no dynamics calls."""

    def __init__(self, features, width=256, depth=4, steps=14):
        super().__init__()
        self.steps = steps
        self.context = nn.Sequential(nn.Linear(features, width), Layer(width), nn.LayerNorm(width))
        self.embed = nn.Linear(steps * 2 + 4, width)
        self.net = nn.Sequential(
            *(Layer(width) for _ in range(depth)), nn.LayerNorm(width), nn.Linear(width, steps * 2)
        )

    def velocity(self, condition, z, t):
        clock = torch.cat((t, 1.0 - t, torch.sin(t * 3.141593), torch.cos(t * 3.141593)), -1)
        return self.net(condition + self.embed(torch.cat((z, clock), -1)))

    def forward(self, x, z, t):
        return self.velocity(self.context(x), z, t)

    def sample(self, x, g, boxes, noise, n=5):
        context = self.context(encode(x, g, boxes))[:, None]
        z = noise
        for i in range(n):
            t = torch.full_like(z[..., :1], (i + 0.10) / n)
            z = z + self.velocity(context, z, t) / n
        basis, mirror = axes(x, g)
        return commands(z.unflatten(-1, (self.steps, 2)), basis[:, None], mirror[:, None]).clamp(
            -1.0, 1.0
        )


def load(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["step"] + 1 != data["steps"]:
        raise ValueError("Incomplete practice model")
    kind = data["kind"]
    cls = {"time": TimeModel, "inverse": Inverse}[kind]
    net = cls(**data["config"])
    net.load_state_dict(data["model"])
    return net.eval().requires_grad_(False).to(device)
