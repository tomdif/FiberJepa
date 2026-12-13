"""Refine a frozen motion forecast in coordinates of the fingertip.

A correction to a predicted turn also displaces the object's center if the
observed contact is maintained. Allow the contact point to slip separately.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from experiments.transfer.records import require
from fiber.contour.model import descriptor, query
from fiber.pro.model import local, next_state, rot, turn
from fiber.pro.search import unit

OUT = Path("models/swivel")
WIDTH = 160
TAGS = {"pivot": (True, True), "direct": (False, True), "pose": (True, False)}


def compose(y, frame, update, pivot):
    """Correct angle and slip. Rotation about the finger preserves local contact."""
    p, b, r = y[..., :2], y[..., 2:4], y[..., 4:6]
    finger = rot(update[..., :2], frame)
    slip = rot(update[..., 2:4], frame)
    angle = update[..., 4:5]
    change = torch.cat([angle.cos(), angle.sin()], -1)
    moved = (p + finger).clamp(9.0, 214.0)
    if pivot:
        arm = p - b
        # Subtract before adding to avoid roundoff in the identity update.
        slip = slip + (arm - rot(arm, change)) + (moved - p)
    return torch.cat((moved, b + slip, rot(r, change)), -1)


def measure(x, action, y, forecast, centers, radii):
    """All coordinates use a frame that follows the initial contact direction."""
    r0 = local(x[..., :2] - x[..., 2:4], x[..., 4:6])
    r1 = local(y[..., :2] - y[..., 2:4], y[..., 4:6])
    axis = unit(-r0)
    view = rot(axis, x[..., 4:6])
    scale = descriptor(centers, radii)
    initial, d0 = query(r0, axis, centers, radii, scale)
    after, d1 = query(r1, axis, centers, radii, scale)
    shape = torch.cat((centers, radii), -1).flatten(-2)
    vectors = torch.cat([x[..., 6:14], action, y[..., 10:14]], -1).unflatten(-1, (7, 2))
    planned = local(vectors, view[..., None, :])
    h = torch.cat(
        [
            planned[..., :2, :],
            planned[..., 2:4, :] / 16.0,
            planned[..., 4:5, :],
            planned[..., 5:, :] / 16.0,
        ],
        -2,
    )
    a = turn(x[..., 4:6], y[..., 4:6])
    # A correction can close a small predicted gap. A distant pass always
    # reduces to the original free-space response.
    gap = torch.minimum(d0, d1).amin(-1, keepdim=True)
    motion = y[..., 12:14].norm(dim=-1, keepdim=True) + 15 * a.abs()
    active = torch.maximum((2.0 - gap) * 0.48, motion * 0.8).clamp(0.0, 1.0)
    features = torch.cat(
        [
            initial,
            after,
            shape / 25.0,
            h.flatten(-2),
            x[..., 14:15] * 3.0,
            a * 3.0,
            r0 / 40.0,
            r1 / 40.0,
            local(r1 - r0, axis) / 12.0,
            forecast,
        ],
        -1,
    )
    return features.clamp(-6, 6), view, active


class Correction(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(82, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.delta = nn.Linear(width, 32)
        self.slip = nn.Sequential(nn.Linear(width + 32, 96), nn.SiLU(), nn.Linear(96, 5))
        for layer in (self.delta, self.slip[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("scales", torch.tensor([4.0, 4.0, 5.0, 5.0, 0.22]))

    def forward(self, f):
        h = self.core(f)
        delta = self.delta(h)
        shift = self.slip(torch.cat([h, delta], -1))
        return shift.tanh() * self.scales, delta


class Swivel(nn.Module):
    def __init__(self, base, correction, *, pivot=True, strength=1.0):
        super().__init__()
        self.base = base
        self.correction = correction
        self.pivot = pivot
        self.strength = strength

    @property
    def offset(self):
        return self.base.offset

    @property
    def radius(self):
        return self.base.radius

    @property
    def rim(self):
        return self.base.rim

    @property
    def kernel(self):
        return self.base.kernel

    def step(self, x, u):
        y, z = self.base.step(x, u)
        f, frame, gate = measure(x, u, y, z, *self.base.parts(x))
        shift, code = self.correction(f)
        scale = self.strength * gate
        out = compose(y, frame, shift * scale, self.pivot)
        state = next_state(x, out, u)
        if x.shape[-1] > 15:
            state = torch.cat((state, x[..., 15:].detach()), -1)
        return state, z + code * scale

    def rollout(self, x, actions):
        path = []
        for action in actions.unbind(-2):
            x, _ = self.step(x, action)
            path.append(x)
        return torch.stack(path, -2)


def restore(tag, device, seed=0, folder=OUT):
    data = torch.load(folder / f"{tag}_{seed}.pt", map_location="cpu", weights_only=True)
    require(
        data["step"] + 1 == data["steps"] and data["tag"] == tag and data["seed"] == seed,
        "Checkpoint",
    )
    net = Correction()
    net.load_state_dict(data["model"], strict=True)
    return net.to(device).eval().requires_grad_(False)
