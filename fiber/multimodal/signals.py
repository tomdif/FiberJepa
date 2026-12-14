"""Data contracts for timestamped observations. A batch may mix missing sensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

STREAMS = ("rgb", "wrist", "state", "touch", "action", "audio", "text")
NUMERIC = ("state", "touch", "action")
IMAGE = ("rgb", "wrist")
CHANNELS = 16
MAX_TEXT = 96


@dataclass(frozen=True)
class Signal:
    """[batch, time, ...] observations, oldest first.

    Each optional boolean present[B,T] controls a whole measurement. A numeric
    signal may have channels[B,T,C] specifying which individual values exist.
    Times[T] or times[B,T] count sample periods relative to the present. If
    unspecified, history ends at zero. Only values at or before zero are input.
    """

    values: Tensor
    present: Tensor | None = None
    times: Tensor | None = None
    channels: Tensor | None = None

    @classmethod
    def now(cls, values: Tensor, present: Tensor | None = None) -> Signal:
        """Add a singleton time axis to a batch of current observations."""
        return cls(values[:, None], None if present is None else present[:, None])


class Samples(NamedTuple):
    values: Tensor
    valid: Tensor
    times: Tensor
    channels: Tensor | None


class Memory(NamedTuple):
    """Fixed-size scene slots, physical anchors, masks and optional numeric history."""

    slots: Tensor
    anchors: Tensor
    visible: Tensor
    trace: Tensor


class Forecast(NamedTuple):
    """One normalized latent and one numeric readout per request.

    Predictions for unavailable numeric coordinates are unspecified. Read only
    coordinates present in the relevant sensor schema, in the same normalized
    units used to supply that sensor.
    """

    latent: Tensor
    values: Tensor


Context = Mapping[str, Signal]


def parse(name: str, signal: Signal, *, check: bool = True) -> Samples:
    """Mask inputs before any learned transformation, including normalization."""
    x = signal.values
    if name not in STREAMS or x.ndim < 3 or min(x.shape) < 1:
        raise ValueError("Unknown or empty observation stream")
    b, t = x.shape[:2]
    device = x.device
    valid = signal.present
    if valid is None:
        valid = torch.ones(b, t, dtype=torch.bool, device=device)
    if valid.shape != (b, t) or valid.dtype != torch.bool or valid.device != device:
        raise ValueError("present must be boolean [batch,time] on the same device")
    stamps = signal.times
    if stamps is None:
        stamps = torch.arange(1 - t, 1, device=device, dtype=torch.float32)
    if stamps.shape == (t,):
        stamps = stamps[None].expand(b, -1)
    if stamps.shape != (b, t) or stamps.device != device:
        raise ValueError("Invalid observation timestamps")
    stamps = stamps.float().masked_fill(~valid, 0)
    if check and (not torch.isfinite(stamps).all() or (stamps > 0).any()):
        raise ValueError("Future observations cannot enter memory")
    channels = signal.channels
    if name in NUMERIC:
        if x.ndim != 3 or x.shape[-1] > CHANNELS or not x.is_floating_point():
            raise ValueError(f"{name} must have 1 to {CHANNELS} floating-point channels")
        if channels is None:
            channels = valid.unsqueeze(-1).expand_as(x)
        elif channels.shape != x.shape or channels.dtype != torch.bool or channels.device != device:
            raise ValueError("channels must match the observation shape and device")
        else:
            channels = channels & valid.unsqueeze(-1)
            valid = valid & channels.any(-1)
        pad = (0, CHANNELS - x.shape[-1])
        x = F.pad(x.float().masked_fill(~channels, 0), pad)
        channels = F.pad(channels, pad)
        if check and not torch.isfinite(x).all():
            raise ValueError("Nonfinite observed measurement")
    else:
        if channels is not None:
            raise ValueError("Only numeric observations have channel masks")
        if name == "text":
            if x.ndim != 3 or x.shape[-1] > MAX_TEXT or x.dtype != torch.long:
                raise ValueError("Use encode_text for UTF-8 inputs")
            x = F.pad(x.masked_fill(~valid[:, :, None], 0), (0, MAX_TEXT - x.shape[-1]))
            if check and (((x < 0) | (x > 256)).any() or (valid & ~(x != 0).any(-1)).any()):
                raise ValueError("Invalid or empty byte sequence")
        else:
            shape = (64, 64, 3) if name in IMAGE else (64, 64)
            if name == "audio" and x.ndim == 5:
                shape = (64, 64, 2)
            if x.shape[2:] != shape or x.dtype != torch.uint8:
                raise ValueError(f"Expected uint8 [batch,time,{shape}] for {name}")
            x = x.masked_fill(~valid.reshape(b, t, *([1] * len(shape))), 0)
    return Samples(x, valid, stamps, channels)
