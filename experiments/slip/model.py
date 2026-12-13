"""Learn contact memory from the mismatch between visual and predicted motion.

On step t the planner can use only observations through t. Simulated impulses
are auxiliary *targets* at training time. All arguments for inference are visual
measurements, the command history or forecasts made from those measurements.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.tempo.swivel import compose, measure
from fiber.pro.model import local, next_state, turn

MEMORY = 16
# Use the same trainable parameters and initialization in every comparison.
# Entries select past context, future code, impulse regression, coefficient.
MODES = {
    "static": (False, True, False, False),
    "visual": (True, True, False, False),
    "pressure": (True, True, True, False),
    "shear": (True, True, True, False),
    "motion": (True, False, True, False),
    "label": (True, True, False, True),
}


def innovation(x, y, seen, frame):
    """Compare fingertip, centroid, angle and surface-relative displacements."""

    def vectors(s):
        return local((s[..., :4] - x[..., :4]).unflatten(-1, (2, 2)), frame[..., None, :]).flatten(
            -2
        )

    def contact(s):
        return local(s[..., :2] - s[..., 2:4], s[..., 4:6])

    slip = contact(seen)
    reference = contact(x)
    measured = vectors(seen)
    spin = turn(x[..., 4:6], seen[..., 4:6])
    discrepancy = torch.cat(
        [
            measured / 14.0,
            spin * 3.0,
            (measured - vectors(y)) / 2.0,
            turn(y[..., 4:6], seen[..., 4:6]) * 18.0,
            (slip - reference) / 8.0,
            (slip - contact(y)) / 2.0,
        ],
        -1,
    )
    # A stationary frame has no weight, even when the finger is nearby.
    movement = measured[..., 2:4].norm(dim=-1, keepdim=True) + 20.0 * spin.abs()
    weight = ((movement - 0.20) / 1.8).clamp(0.0, 1.0)
    return discrepancy.clamp(-6.0, 6.0), weight


def normalize(total):
    return total[..., :-1] / (0.75 + total[..., -1:])


def prior(increments):
    """At each decision use the evidence ending just before this transition."""
    previous = F.pad(increments[..., :-1, :], (0, 0, 1, 0))
    return normalize(previous.cumsum(-2))


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Linear(96, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
        )
        self.message = nn.Linear(96, MEMORY + 1)
        self.past = nn.Linear(96, 4)
        self.material = nn.Linear(MEMORY, 1)

    def forward(self, f, discrepancy, weight):
        r = self.read(torch.cat((f, discrepancy), -1))
        signals = self.message(r)
        attention = weight * (0.10 + 1.9 * signals[..., -1:].sigmoid())
        return torch.cat([signals[..., :-1].tanh(), torch.ones_like(weight)], -1) * attention, r


class Adaptation(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = Evidence()
        self.fuse = nn.Sequential(
            nn.Linear(82 + MEMORY, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
        )
        self.joint = nn.Linear(160, 32)
        self.reaction = nn.Linear(160, 4)
        self.pose = nn.Sequential(nn.Linear(160 + 32 + 4, 96), nn.SiLU(), nn.Linear(96, 5))
        for layer in [self.pose[-1], self.joint]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("scale", torch.tensor((3.0, 3.0, 6.0, 6.0, 0.32)))

    def forward(self, f, history):
        h = self.fuse(torch.cat((f, history), -1))
        code = self.joint(h)
        impulses = self.reaction(h)
        correction = self.pose(torch.cat([h, code, impulses], -1))
        return correction.tanh() * self.scale, code, impulses


def proposal(base, x, action):
    y, z = base.step(x, action)
    f, frame, gate = measure(x, action, y, z, *base.parts(x))
    return f, frame, gate, y, z


def corrected(model, pack, history, strength=1.0):
    f, frame, gate, y, z = pack
    delta, update, forces = model(f, history)
    scale = gate * strength
    out = compose(y, frame, delta * scale, True)
    return out, z + update * scale, forces


def advance(model, base, x, u, history, strength=1.0):
    out, z, forces = corrected(model, proposal(base, x, u), history, strength)
    state = next_state(x, out, u)
    if x.shape[-1] > 15:
        state = torch.cat((state, x[..., 15:].detach()), -1)
    return state, z, forces
