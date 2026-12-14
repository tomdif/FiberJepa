"""Portable input conversions. Only PyTorch is required at inference."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def encode_text(strings: Sequence[str], max_bytes: int = 96, device=None) -> Tensor:
    """UTF-8 in order, zero reserved for right padding. Never silently truncate."""
    if isinstance(strings, str) or not strings or max_bytes < 1:
        raise ValueError("Expected a nonempty list of strings")
    rows = []
    for line in strings:
        row = [b + 1 for b in line.encode("utf-8")]
        if not 0 < len(row) <= max_bytes:
            raise ValueError(f"Expected 1 to {max_bytes} bytes")
        rows.append(row + [0] * (max_bytes - len(row)))
    return torch.tensor(rows, dtype=torch.long, device=device)


class SpeechFeatures(nn.Module):
    """16 kHz mono to 64 by 64 log-mel images. Fit no corpus statistics.

    PCM value range [-1,1]. Center short signals in a one-second window,
    crop longer signals around their midpoint. Quantization here is deliberate
    so the CPU preprocessing path and inference use the same representation.
    """

    def __init__(self):
        super().__init__()
        freq = torch.linspace(0, 8000, 257)
        mel = 2595 * torch.log10(1 + torch.tensor([40.0, 7800.0]) / 700)
        edges = 700 * (10 ** (torch.linspace(mel[0], mel[1], 66) / 2595) - 1)
        a, b, c = (x[:, None] for x in (edges[:-2], edges[1:-1], edges[2:]))
        bank = torch.minimum((freq - a) / (b - a), (c - freq) / (c - b)).clamp(min=0)
        self.register_buffer("filters", bank / bank.sum(dim=1, keepdim=True))
        self.register_buffer("window", torch.hann_window(400))

    @torch.no_grad()
    def forward(self, pcm: Tensor) -> Tensor:
        if pcm.ndim != 2 or not pcm.is_floating_point() or pcm.shape[1] == 0:
            raise ValueError("Expected floating waveforms [batch, samples]")
        x = pcm.float()
        extra = x.shape[1] - 16000
        if extra < 0:
            x = F.pad(x, ((-extra) // 2, -extra - (-extra) // 2))
        else:
            x = x[:, extra // 2 : extra // 2 + 16000]
        if not torch.isfinite(x).all():
            raise ValueError("Invalid audio")
        with torch.autocast(device_type=x.device.type, enabled=False):
            power = (
                torch.stft(
                    x,
                    512,
                    hop_length=160,
                    win_length=400,
                    window=self.window.float(),
                    return_complex=True,
                )
                .abs()
                .square()
            )
            feat = (self.filters.float() @ power).clamp_min(1e-7).log()
            feat = F.interpolate(feat, size=64, mode="linear", align_corners=False)
            std, mean = torch.std_mean(feat, dim=(1, 2), correction=0, keepdim=True)
            return (((feat - mean) / std.clamp_min(0.1)).clamp(-3, 3) * 42.5 + 127.5).round().byte()
