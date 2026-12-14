"""Sensor front ends and fixed-size latent attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .signals import CHANNELS, IMAGE, MAX_TEXT, NUMERIC, STREAMS


def parameter(*shape, scale=0.2):
    return nn.Parameter(torch.randn(*shape) * scale)


class Attention(nn.Module):
    """Pre-normalized multi-head attention with per-head QK normalization."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, context, valid=None):
        b, n, d = x.shape
        size = d // self.heads
        q = self.query(x).reshape(b, n, self.heads, size).transpose(1, 2)
        kv = self.key_value(context).reshape(b, -1, 2, self.heads, size).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q = F.rms_norm(q, (size,), eps=1e-5)
        k = F.rms_norm(k, (size,), eps=1e-5)
        mask = None if valid is None else valid[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    """No query-to-query path in cross attention, even for mixed forecast horizons."""

    def __init__(self, width, heads, scale):
        super().__init__()
        self.before = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(3 * width, width),
        )
        self.scale = scale

    def forward(self, x, context=None, valid=None):
        y = self.before(x)
        x = x + self.scale * self.attention(y, y if context is None else context, valid)
        return x + self.scale * self.ff(x)


class Clock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer(
            "freq", torch.exp(torch.linspace(math.log(0.01), math.log(2.75), 16)), persistent=False
        )
        self.net = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        phase = t[..., None] * self.freq
        return self.net(torch.cat((phase.cos(), phase.sin()), -1))


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.path = nn.Sequential(
            nn.GroupNorm(4, d),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
            nn.GroupNorm(4, d),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + 0.5 * self.path(x)


class Patches(nn.Module):
    """Per-sample normalization. Padding one example cannot change another."""

    def __init__(self, channels, width):
        super().__init__()
        k = max(16, width // 4 // 8 * 8)
        self.stem = nn.Sequential(
            nn.Conv2d(channels, k, 5, 2, 2, bias=False),
            nn.GroupNorm(4, k),
            nn.SiLU(),
            nn.Conv2d(k, k, 3, 2, 1, bias=False),
            Residual(k),
            nn.GroupNorm(4, k),
            nn.SiLU(),
            nn.Conv2d(k, 2 * k, 3, 2, 1, bias=False),
            Residual(2 * k),
            nn.GroupNorm(4, 2 * k),
            nn.SiLU(),
            nn.Conv2d(2 * k, width, 3, 2, 1, bias=False),
        )
        self.position = parameter(1, 16, width)
        self.output = nn.LayerNorm(width)

    def forward(self, x):
        x = self.stem(x.float() * (1 / 127.5) - 1.0)
        return self.output(x.flatten(2).transpose(1, 2)) + self.position


class Phrases(nn.Module):
    def __init__(self, width):
        super().__init__()
        k = max(32, width // 2)
        self.bytes = nn.Embedding(257, k, padding_idx=0)
        self.blocks = nn.Sequential(
            nn.Conv1d(k, k, 5, 2, 2, bias=False),
            nn.GELU(),
            nn.Conv1d(k, width, 5, 2, 2, bias=False),
            nn.GELU(),
            nn.Conv1d(width, width, 3, 1, 1, bias=False),
        )
        self.position = parameter(1, MAX_TEXT // 4, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        tokens = self.blocks(self.bytes(x).transpose(1, 2)).transpose(1, 2)
        return self.norm(tokens) + self.position, (x.reshape(len(x), -1, 4) != 0).any(-1)


def differences(samples, previous=None):
    """Backward rates only where both readings exist and time advances."""
    values, _, times, channels = samples
    if previous is None:
        previous = (values[:, :1], times[:, :1], channels[:, :1])
    before, then, seen = previous
    last = torch.cat((before, values[:, :-1]), 1)
    delta = times - torch.cat((then, times[:, :-1]), 1)
    valid = channels & torch.cat((seen, channels[:, :-1]), 1) & (delta[:, :, None] > 0)
    rate = (values - last) / delta.clamp_min(1e-4)[:, :, None]
    # Compress fast outliers while preserving sign and small differences.
    return torch.cat((torch.asinh(rate.masked_fill(~valid, 0) * 8), valid.float()), -1)


class Sensors(nn.Module):
    def __init__(self, width, motion=False, stereo=False):
        super().__init__()
        self.rgb = Patches(3, width)
        self.stereo = stereo
        self.audio = Patches(2 if stereo else 1, width)
        self.text = Phrases(width)
        self.vector = nn.Sequential(
            nn.Linear(2 * CHANNELS, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
        )
        self.rates = (
            nn.Sequential(
                nn.Linear(2 * CHANNELS, width, bias=False),
                nn.SiLU(),
                nn.Linear(width, width, bias=False),
            )
            if motion
            else None
        )
        self.types = parameter(len(STREAMS), width, scale=0.55)
        self.clock = Clock(width)
        self.norm = nn.LayerNorm(width)

    def content(self, name, samples, previous=None):
        """Front-end features before sensor and time tags. Numeric rates depend on history."""
        x, valid, _, channels = samples
        b, t = valid.shape
        x = x.flatten(0, 1)
        if name in NUMERIC:
            y = self.vector(torch.cat((x, channels.flatten(0, 1).float()), -1)).unsqueeze(1)
            if self.rates is not None and name in ("state", "touch"):
                y = y + self.rates(differences(samples, previous).flatten(0, 1))[:, None]
        elif name in IMAGE:
            y = self.rgb(x.permute(0, 3, 1, 2))
        elif name == "audio":
            if x.ndim == 4:
                if not self.stereo:
                    raise ValueError("Use a stereo-enabled checkpoint for two-plane audio")
                x = x.permute(0, 3, 1, 2)
            elif self.stereo:
                x = torch.stack([x, torch.full_like(x, 128)], 1)
            else:
                x = x.unsqueeze(1)
            y = self.audio(x)
        else:
            y, text_mask = self.text(x)
        mask = valid[:, :, None].expand(b, t, y.size(1))
        if name == "text":
            mask = mask & text_mask.reshape(b, t, -1)
        return y.reshape(b, t, y.size(1), -1), mask

    def stamp(self, name, y, mask, times):
        """Place already encoded observations relative to the current prediction time."""
        tags = self.types[STREAMS.index(name)] + self.clock(times)
        tokens = y + tags[:, :, None]
        return self.norm(tokens.flatten(1, 2)), mask.flatten(1, 2)

    def forward(self, name, samples, previous=None):
        y, mask = self.content(name, samples, previous)
        return self.stamp(name, y, mask, samples.times)
