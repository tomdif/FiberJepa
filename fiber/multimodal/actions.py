"""Causal command fibers represented by ordered moments on each requested prefix."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .signals import CHANNELS

COORDINATES = ("fiber", "cosine", "raw", "raw_area")


def chronology(length: int, order: int, *, aggregate: bool = False) -> Tensor:
    """Chronological controls with the same L2 energy as the complete cosine transform.

    The inference ablation replaces every command by the prefix mean. It
    therefore stays in the coordinate system used to train this control.
    """
    if not 1 <= length <= order + 1:
        raise ValueError("Chronological basis must retain every issued command")
    matrix = torch.full((length, length), 1.0 / length) if aggregate else torch.eye(length)
    return F.pad(matrix / math.sqrt(length), (0, 0, 0, order + 1 - length))


def basis(length: int, order: int, *, device=None) -> Tensor:
    """Average and zero-sum DCT modes, scaled to mean-square units.

    The constant row yields the per-coordinate mean. All other rows sum to
    zero. Dropping them removes order while leaving the total and horizon
    available. With order >= length - 1 the transform is invertible.
    """
    if length < 1 or order < 0:
        raise ValueError("Invalid prefix length or order")
    h = torch.arange(length, dtype=torch.float64, device=device) + 0.5
    k = torch.arange(1, order + 1, dtype=torch.float64, device=device)
    w = math.sqrt(2.0) * torch.cos((math.pi / length) * k[:, None] * h[None])
    w = torch.where((k < length)[:, None], w - w.mean(-1, keepdim=True), 0)
    return (torch.cat((torch.ones_like(h[None]), w)) / length).float()


def fibers(plan: Tensor, horizons: Sequence[int], order: int = 7) -> Tensor:
    """Reference transform [B,T,A] -> [B,queries,order+1,A]. Horizon zero is empty."""
    if plan.ndim != 3 or not plan.is_floating_point() or order < 0:
        raise ValueError("Expected floating command sequences")
    if not horizons or any(type(h) is not int or h < 0 or h > plan.shape[1] for h in horizons):
        raise ValueError("A request exceeds the supplied plan")
    coeffs = []
    for h in horizons:
        if h == 0:
            coeffs.append(
                plan.new_zeros((len(plan), order + 1, plan.shape[-1]), dtype=torch.float32)
            )
        else:
            coeffs.append(basis(h, order, device=plan.device) @ plan[:, :h].float())
    return torch.stack(coeffs, 1)


def signed_area(plan: Tensor) -> Tensor:
    """One oriented area per actuator pair and prefix, closed back to the origin.

    Returns a skew-symmetric [B,T+1,A,A] tensor. The zero prefix is included.
    If all commands along a path are parallel, every entry is zero. Reversing
    the order of commands negates the final areas. No environment geometry
    is used. This is the antisymmetric second level of the path signature.
    """
    if plan.ndim != 3 or not plan.is_floating_point():
        raise ValueError("Invalid plan")
    with torch.autocast(device_type=plan.device.type, enabled=False):
        steps = plan.float()
        start = steps.cumsum(1) - steps
        cross = start.unsqueeze(-1) * steps.unsqueeze(-2)
        area = (cross - cross.transpose(-2, -1)).cumsum(1) * 0.5
        return F.pad(area, (0, 0, 0, 0, 1, 0))


class ActionCondition(nn.Module):
    """One representation for every actuator schema. Only the requested prefix is visible."""

    def __init__(
        self,
        width: int,
        order: int,
        max_steps: int,
        motion: bool = False,
        coordinates: str = "fiber",
    ):
        super().__init__()
        if coordinates not in COORDINATES:
            raise ValueError("Unknown action representation")
        self.raw = coordinates in ("raw", "raw_area")
        self.with_area = coordinates in ("fiber", "raw_area")
        self.order = order
        self.motion = motion
        if motion:
            self.register_buffer(
                "pairs", torch.triu_indices(CHANNELS, CHANNELS, offset=1), persistent=False
            )
        self.max_steps = max_steps
        table = torch.zeros(max_steps + 1, order + 1, max_steps)
        if self.raw:
            collapsed = torch.zeros_like(table)
            for h in range(1, order + 2):
                table[h, :, :h] = chronology(h, order)
                collapsed[h, :, :h] = chronology(h, order, aggregate=True)
            self.register_buffer("collapsed", collapsed, persistent=False)
        else:
            for h in range(1, max_steps + 1):
                table[h, :, :h] = basis(h, order)
        self.register_buffer("table", table, persistent=False)
        self.encode = nn.Sequential(
            nn.Linear((order + 2) * CHANNELS + (self.pairs.size(1) if motion else 0), width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
        )

    def forward(self, plan, indices, present, channels, *, aggregate_only, check):
        if plan.ndim != 3 or not plan.is_floating_point():
            raise ValueError("Expected actions [batch,time,channels]")
        b, t, c = plan.shape
        if t > self.max_steps or t < 1 or not 1 <= c <= CHANNELS:
            raise ValueError("Plan length or actuator count out of range")
        if present is None:
            present = torch.ones(b, dtype=torch.bool, device=plan.device)
        if present.shape != (b,) or present.dtype != torch.bool:
            raise ValueError("Plan availability must be boolean [batch]")
        if channels is None:
            channels = present[:, None].expand(b, c)
        elif channels.shape != (b, c) or channels.dtype != torch.bool:
            raise ValueError("Plan channel mask must be boolean [batch,channels]")
        else:
            channels = channels & present[:, None]
        u = plan.float().masked_fill(~channels[:, None], 0)
        if check and not torch.isfinite(u).all():
            raise ValueError("Nonfinite command")
        # Keep the zeroth moment in FP32. Computing the decomposition in
        # reduced precision can make a matched pair differ in its mean.
        with torch.autocast(device_type=u.device.type, enabled=False):
            if self.raw and check and (indices > self.order + 1).any():
                raise ValueError("Insufficient chronological slots")
            table = self.collapsed if self.raw and aggregate_only else self.table
            tab = table.index_select(0, indices)[:, :, :t].float()
            coeff = (tab.flatten(0, 1) @ u).reshape(b, len(indices), self.order + 1, c)
            if aggregate_only and not self.raw:
                coeff = F.pad(coeff[:, :, :1], (0, 0, 0, self.order))
            width = channels[:, None, None].expand(-1, len(indices), 1, -1)
            summary = F.pad(torch.cat((coeff, width.float()), 2), (0, CHANNELS - c)).flatten(2)
            if self.motion:
                if aggregate_only or not self.with_area:
                    area = summary.new_zeros((b, len(indices), self.pairs.size(1)))
                else:
                    raw = signed_area(u).index_select(1, indices)
                    matrix = F.pad(raw, (0, CHANNELS - c, 0, CHANNELS - c))
                    area = matrix[:, :, self.pairs[0], self.pairs[1]]
                    area = area / indices.clamp_min(1)[None, :, None]
                summary = torch.cat((summary, area), -1)
        available = channels.any(-1)[:, None] & (indices[None] > 0)
        encoded = self.encode(summary).masked_fill(~available.unsqueeze(-1), 0)
        # This view contains only the prefix moments. The mask and area are
        # never a back channel for an omitted or aggregate-only plan.
        return encoded, summary[:, :, : (self.order + 1) * CHANNELS]
