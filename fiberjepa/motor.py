"""Causal motor prediction. State displacements are integrated along the issued path.

The shared latent context can include other observations, such as a frame
from a camera. No sensor or task identifier selects learned parameters.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiber.multimodal.signals import CHANNELS

PAST = 2
MODES = ("joint", "physical", "teacher", "numeric", "mean", "plain", "shuffled")


class Observation(NamedTuple):
    state: Tensor
    visible: Tensor
    touch: Tensor
    contact: Tensor
    previous: Tensor
    active: Tensor
    latent: Tensor


class Response(NamedTuple):
    change: Tensor
    target: Tensor


def strip(x: Tensor):
    """Add a typed mask instead of using zeros to mean missing."""
    if x.ndim not in (2, 3) or not x.is_floating_point() or not 0 < x.size(-1) <= CHANNELS:
        raise ValueError("Expected numeric readings")
    return F.pad(x, (0, CHANNELS - x.shape[-1]))


class Motor(nn.Module):
    """Combine an instantaneous gain and an ordered, learned transient.

    Widths of the actuator and observation schemas can differ. The gain
    is a mixture of shared linear maps. We initialize one recurrent state
    from the context. Each action produces one change in measured units
    and contributes to predicting the future embedding. All outputs are
    causal in the plan.
    """

    def __init__(self, mode="joint", width=160, latent=128, rank=16):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown training control")
        self.mode = mode
        inputs = 7 * CHANNELS
        self.gain = nn.Sequential(
            nn.Linear(3 * CHANNELS, 64), nn.SiLU(), nn.Linear(64, rank), nn.Tanh()
        )
        self.kernel = nn.Parameter(torch.randn(rank, CHANNELS, CHANNELS) * 0.01)
        self.init = nn.Sequential(
            nn.Linear(inputs + latent, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.step = nn.GRU(2 * CHANNELS, width, batch_first=True)
        self.change = nn.Sequential(
            nn.Linear(width + 2 * CHANNELS, width), nn.SiLU(), nn.Linear(width, CHANNELS)
        )
        self.embedding = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, latent))
        nn.init.normal_(self.change[-1].weight, std=0.001)
        nn.init.zeros_(self.change[-1].bias)

    def forward(self, obs: Observation, plan: Tensor) -> Response:
        x, seen, t, force, old, act, z = obs
        u = strip(plan).masked_fill(~act[:, None], 0.0)
        # Use the prefix mean at each query for the separate order control.
        context = torch.cat((seen.float(), force.float(), act.float()), -1)
        m = self.gain(context) @ self.kernel.flatten(1)
        kernel = m.view(len(x), CHANNELS, CHANNELS)
        z = z * math.sqrt(z.size(-1)) if self.mode not in ("teacher", "numeric") else z * 0
        aux = torch.cat(
            (
                context,
                x.masked_fill(~seen, 0),
                t.masked_fill(~force, 0),
                old.masked_fill(~act[:, None], 0).flatten(1),
                z,
            ),
            -1,
        )
        init = self.init(aux).unsqueeze(0)
        if self.mode == "mean":
            # One constant plan per requested prefix. The diagonal has
            # access to exactly the same totals as the ordered model.
            b, h, a = u.shape
            total = u.cumsum(1) / torch.arange(1, h + 1, device=x.device)[None, :, None]
            u = total[:, :, None, :].expand(-1, -1, h, -1).reshape(-1, h, a)
            init = init.repeat_interleave(h, dim=1)
            kernel = kernel.repeat_interleave(h, dim=0)
        reference = u @ kernel
        if self.mode == "plain":
            reference = reference * 0.0
        signal = torch.cat((u, reference), -1)
        path, _ = self.step(signal, init.contiguous())
        residual = self.change(torch.cat((path, signal), -1))
        y = (reference + residual).cumsum(1)
        if self.mode == "mean":

            def diagonal(r):
                return r.reshape(b, h, h, -1).diagonal(dim1=1, dim2=2).transpose(1, 2)

            y, path = diagonal(y), diagonal(path)
        latent = F.normalize(self.embedding(path[:, -1]), dim=-1)
        return Response(y, latent)
