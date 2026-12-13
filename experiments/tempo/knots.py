"""Allocate steering corrections to three predicted events along a push.

An event predicts a time, an observed motion and a contact embedding. The
time places the correction on the proposed command sequence. No future
image or call to a simulator is needed when sampling a path.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from experiments.transfer.records import require
from fiber.tempo.features import axes, commands, encode
from fiber.tempo.model import Inverse, load

from .rally import desire
from .tournament import FILES, H

OUT = Path("models/knots")
COUNT, GEOMETRY, CODE = 3, 12, 32
DIM = GEOMETRY + CODE
# Use motion events, geometric loss, embedding loss.
MODES = {
    "event": (True, 0.45, 0.35),
    "clock": (False, 0.45, 0.35),
    "pose": (True, 0.45, 0.0),
    "free": (True, 0.0, 0.0),
}


def weights(times, steps):
    """Each command attends to predicted events in temporal proximity.

    The three event times are relative to now. A one-command lookahead
    lets a steering change begin before contact.
    """
    dt = times[..., None, :] - steps[:, None] - 1.0
    return (-0.115 * dt.square()).softmax(-1)


class Knots(Inverse):
    """A conditional flow with event-local corrections to the velocity."""

    def __init__(self, features=52, width=256):
        super().__init__(features, width, 4)
        self.guide = nn.Linear(3, width, bias=False)
        self.predict = nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Linear(192, COUNT * DIM))
        self.steer = nn.Sequential(nn.Linear(DIM, 96), nn.SiLU(), nn.Linear(96, 2 * H))
        self.register_buffer("positions", torch.arange(1, H + 1, dtype=torch.float32))
        nn.init.zeros_(self.guide.weight)
        nn.init.zeros_(self.steer[-1].weight)
        nn.init.zeros_(self.steer[-1].bias)
        self.fastest = 1.0
        self.timely = 1.0
        self.gain = 1.0

    def learn(self, condition, z, t):
        phase = t * 3.141593
        clock = torch.cat([t, 1.0 - t, phase.sin(), phase.cos()], -1)
        h = condition + self.embed(torch.cat((z, clock), -1))
        for j in range(len(self.net) - 1):
            h = self.net[j](h)
        fields = self.predict(h).unflatten(-1, (COUNT, DIM))
        when = fields[..., 0] * 7.0 + 7.0
        w = weights(when, self.positions)
        updates = self.steer(fields).unflatten(-1, (H, 2)).transpose(-2, -3)
        delta = (w[..., None] * updates).sum(-2).flatten(-2)
        return self.net[-1](h) + self.gain * delta, fields

    def sample(self, x, g, boxes, noise, n=5):
        prompt = desire(x, g, self.fastest, self.timely)
        context = (self.context(encode(x, g, boxes)) + self.guide(prompt))[:, None]
        z = noise
        for i in range(n):
            t = torch.full_like(z[..., :1], (i + 0.10) / n)
            z = z + self.learn(context, z, t)[0] / n
        basis, mirror = axes(x, g)
        return commands(z.unflatten(-1, (H, 2)), basis[:, None], mirror[:, None]).clamp(-1.0, 1.0)


def warm(device):
    model = Knots().to(device)
    base = load(Path("models") / FILES[1], device)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    require(
        not unexpected
        and all(k.startswith(("guide.", "predict.", "steer.", "positions")) for k in missing),
        "Trunk changed",
    )
    return model


def restore(name, device, seed=0, folder=OUT):
    data = torch.load(folder / f"{name}_{seed}.pt", map_location="cpu", weights_only=True)
    require(
        data["tag"] == name and data["seed"] == seed and tuple(data["mode"]) == MODES[name],
        "Knot model metadata",
    )
    require(
        data["step"] == data["steps"] and data["history"][-1]["step"] == data["step"], "Partial fit"
    )
    result = Knots()
    result.load_state_dict(data["model"])
    return result.eval().requires_grad_(False).to(device)
