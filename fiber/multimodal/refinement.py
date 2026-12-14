"""Optional shared fine-motion readout. No dataset parameters or identifiers.

A forecast can retain its original displacement, hold the last reading,
or continue either recent velocity. A learned low-rank response accounts for
non-inertial motion. The gate uses the predicted embedding and sensor masks.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .response import features
from .signals import CHANNELS, STREAMS

MODES = ("none", "local", "latent")
STATE = STREAMS.index("state")
TOUCH = STREAMS.index("touch")
RANK = 16
DESCRIPTOR = CHANNELS * 4 + 5


class Inputs(NamedTuple):
    signals: Tensor
    context: Tensor
    latent: Tensor
    motion: Tensor
    valid: Tensor


def read(
    trace,
    kinds,
    steps,
    visible,
    coeff,
    latent,
    change,
    commands,
    plan=None,
    present=None,
    channels=None,
    cue=None,
):
    """Build exactly the same inputs for a live call and a frozen training sample."""
    b, n = latent.shape[:2]
    data = features(trace)
    if coeff is None:
        coeff = data.new_zeros(b, n, commands)
    active = torch.zeros(b, CHANNELS, dtype=torch.bool, device=data.device)
    if plan is not None:
        width = plan.shape[-1]
        if channels is None:
            channels = torch.ones(b, width, dtype=torch.bool, device=data.device)
        if present is not None:
            channels = channels & present[:, None]
        active = F.pad(channels, (0, CHANNELS - width))
    # The two most recent intervals and availability are retained in Memory.trace.
    _, mask, times = trace.split([CHANNELS, CHANNELS, 1], -1)
    numeric = (kinds == STATE) | (kinds == TOUCH)
    index = (kinds == TOUCH).long()
    dt = times[:, :2, -1] - times[:, :2, -2]
    recent = (mask[:, :2, -2].bool() & (dt > 0)).index_select(1, index)
    valid = visible & recent & numeric[None, :, None] & (steps > 0)[None, :, None]
    if cue is not None:
        valid = valid & (cue.abs().sum(-1) == 0)[:, None, None]
    # First six blocks in features are level, 2*older rate and 2*latest rate
    # for each of state and touch. The final two blocks are past actions.
    history = data[:, : 6 * CHANNELS].reshape(b, 2, 3, CHANNELS)
    rates = history.index_select(1, index)[:, :, 1:] * 0.5
    extrapolation = rates * steps[None, :, None, None].float()
    original = change.float()
    motion = torch.cat((original[:, :, None], extrapolation), 2)
    level = data[:, None].expand(-1, n, -1)
    signal = torch.cat((level, coeff.float(), original), -1)
    schema = torch.cat((mask[:, :, -1].flatten(1), active.float()), -1)[:, None].expand(-1, n, -1)
    h = steps.float()
    info = torch.stack(
        (
            (kinds == STATE).float(),
            (kinds == TOUCH).float(),
            h / 8,
            (1 + h).reciprocal(),
            torch.log1p(h),
        ),
        -1,
    )
    ctx = torch.cat((schema, info[None].expand(b, -1, -1)), -1)
    return Inputs(signal, ctx, latent.float(), motion, valid)


class Refiner(nn.Module):
    """All targets use the same bank and one scale per physical coordinate."""

    def __init__(self, latent, order, mode):
        super().__init__()
        if mode not in ("local", "latent"):
            raise ValueError("Unknown refinement")
        self.conditioned = mode == "latent"
        self.gate = nn.Sequential(
            nn.Linear(latent + DESCRIPTOR, 128), nn.SiLU(), nn.Linear(128, 4 * CHANNELS + RANK)
        )
        self.response = nn.Linear((10 + order) * CHANNELS, RANK * CHANNELS)
        prior = torch.tensor([1.0, 0.0, -1.0, -1.0])
        self.register_buffer("prior", prior[:, None], persistent=False)
        nn.init.normal_(self.response.weight, std=1e-4)
        nn.init.zeros_(self.response.bias)
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, inputs):
        signals, context, z, paths, valid = inputs
        if not self.conditioned:
            z = torch.zeros_like(z)
        raw = self.gate(torch.cat((context, z * math.sqrt(z.size(-1))), -1)).float()
        logits, weights = raw.split((4 * CHANNELS, RANK), dim=-1)
        blend = (logits.unflatten(-1, (4, CHANNELS)) + self.prior).softmax(-2)
        # Index 1 is persistence, with displacement zero.
        original = paths[..., 0, :]
        trajectory = blend[..., 0, :] * original + (blend[..., 2:, :] * paths[..., 1:, :]).sum(-2)
        response = self.response(signals).float().unflatten(-1, (RANK, CHANNELS))
        learned = (response * weights.tanh().unsqueeze(-1)).sum(-2)
        return torch.where(valid, trajectory + learned, original)
