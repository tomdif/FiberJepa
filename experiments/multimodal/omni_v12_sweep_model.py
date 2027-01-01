"""A frozen visual teacher and a compact predictor under synthetic light changes.

The image sweep is a set of spatial exposure counterfactuals, not a depth
estimate. The numerical magnitudes are fixed across camera types and tasks.
Only use an adjustment when held-out pixels independently support it.
"""

import torch
from torch import nn

from . import omni_v12_control as core

MODES = ["paired", "sweep"]


def lights(x):
    if x.ndim != 4 or x.shape[-1] != 3 or x.dtype != torch.uint8:
        raise ValueError("RGB batch required")
    h, w = x.shape[1:3]
    y, u = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=x.device),
        torch.linspace(-1.0, 1.0, w, device=x.device),
        indexing="ij",
    )
    # Rotate a smooth light field across the corrected exposure.
    field = torch.stack([u, y, -u, -y])
    gain = torch.exp(
        0.27 * field[:, None]
        + 0.08
        * field.roll(1, 0)[:, None]
        * torch.tensor([1.0, 0.0, -1.0], device=x.device)[None, :, None, None]
    )
    return (x[:, None].float() * gain.permute(0, 2, 3, 1)).round().clamp(0, 255).byte()


def encode(teacher, raw, fixed):
    inputs = torch.cat([raw[:, None], fixed[:, None], lights(fixed)], 1)
    return teacher(inputs.flatten(0, 1)).unflatten(0, (-1, 6))


class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = core.mlp(6 * 256, 256, 384)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, code, active, mode):
        if mode not in MODES:
            raise ValueError(mode)
        if code.shape != (len(code), 6, 256) or active.shape != (len(code),):
            raise ValueError("Shape mismatch")
        a, b = code[:, 0], code[:, 1]
        d = code[:, 2:] - b[:, None] if mode == "sweep" else (a - b)[:, None].expand(-1, 4, -1)
        updates = self.delta(torch.cat((b, a - b, d.flatten(1)), 1))
        return torch.where(active[:, None], b + updates.float(), a)
