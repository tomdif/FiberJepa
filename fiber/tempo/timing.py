"""Ask an inverse flow to arrive on a specific tick."""

from __future__ import annotations

import torch

from fiber.pro.search import unit

from .features import axes, commands, encode
from .model import Inverse

DIM = 5


def timing(x, g, steps):
    """Condition on both the length and the implied pace of a demonstration."""
    d = g[..., 2:4] - x[..., 2:4]
    skid = x[..., 6:8] * 5.9 + x[..., 8:10] * 0.5
    arm = x[..., :2] + skid - x[..., 2:4] + unit(d) * 22.0
    a = arm.abs().amax(-1)
    b = d.abs().amax(-1)
    eta = (a + b) / 17.7
    speed = eta / steps.clamp_min(1.0)
    return torch.stack(
        [
            steps / 10.0,
            (steps - eta) / 4.0,
            speed,
            (steps - 4.0).clamp(-3.0, 3.0) / 3,
            (steps - 10.0).clamp(-4.0, 4.0) / 4,
        ],
        -1,
    )


class Timed(Inverse):
    def sample_for(self, x, g, boxes, noise, when, n=6):
        features = encode(x, g, boxes)[:, None].expand(-1, noise.shape[1], -1)
        t0 = timing(x[:, None], g[:, None], when)
        context = self.context(torch.cat([features, t0], -1))
        z = noise
        for i in range(n):
            t = torch.full_like(z[..., :1], (i + 0.10) / n)
            z = z + self.velocity(context, z, t) / n
        basis, mirror = axes(x, g)
        return commands(z.unflatten(-1, (self.steps, 2)), basis[:, None], mirror[:, None]).clamp(
            -1.0, 1.0
        )


def read_timed(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["kind"] != "timed" or data["step"] + 1 != data["steps"]:
        raise ValueError("Expected a completed time-conditioned flow")
    net = Timed(**data["config"])
    net.load_state_dict(data["model"])
    return net.eval().requires_grad_(False).to(device)
