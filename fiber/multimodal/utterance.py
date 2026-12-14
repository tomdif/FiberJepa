"""Complete spoken and written sentences for the same temporal front ends."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .features import SpeechFeatures
from .signals import MAX_TEXT, Signal

SEGMENTS = 4


def fragments(line: str) -> list[bytes]:
    """Losslessly split on UTF-8 boundaries, preferring the last word boundary."""
    if not isinstance(line, str) or not line:
        raise ValueError("Expected nonempty text")
    x = line.encode("utf-8")
    parts = []
    while len(x) > MAX_TEXT:
        boundary = x.rfind(b" ", 0, MAX_TEXT) + 1
        if boundary == 0:
            boundary = MAX_TEXT
            while x[boundary] & 0xC0 == 0x80:
                boundary -= 1
        parts.append(x[:boundary])
        x = x[boundary:]
    return parts + [x]


def sentences(strings: Sequence[str], *, device=None) -> Signal:
    """One or more right-aligned observations per written sentence. Preserve all bytes."""
    if not strings or isinstance(strings, str):
        raise ValueError("Expected a list of strings")
    lines = [fragments(s) for s in strings]
    width = max(map(len, lines))
    data = torch.zeros(len(lines), width, MAX_TEXT, dtype=torch.long)
    for i, chunks in enumerate(lines):
        for j, chunk in enumerate(chunks, start=width - len(chunks)):
            data[i, j, : len(chunk)] = torch.tensor([b + 1 for b in chunk])
    data = data.to(device=device)
    return Signal(data, (data != 0).any(-1))


class UtteranceFeatures(nn.Module):
    """An entire 16 kHz mono recording, divided into consecutive log-mel patches.

    The time axis of a complete recording is resized to 4 × 64 columns after
    computing the spectrum. There is no pitch shift or center crop. The final
    observation is the end of the recording, never an intermediate time.
    """

    def __init__(self):
        super().__init__()
        self.bank = SpeechFeatures()

    @torch.no_grad()
    def forward(self, pcm: Tensor, lengths: Tensor | None = None) -> Tensor:
        if pcm.ndim != 2 or not pcm.is_floating_point() or not len(pcm):
            raise ValueError("Expected floating-point PCM [batch,samples]")
        b, w = pcm.shape
        if lengths is None:
            lengths = torch.full((b,), w, dtype=torch.long, device=pcm.device)
        if (
            lengths.dtype != torch.long
            or lengths.device != pcm.device
            or lengths.shape != (b,)
            or (lengths <= 256).any()
            or (lengths > w).any()
        ):
            raise ValueError("Invalid audio lengths")
        with torch.autocast(device_type=pcm.device.type, enabled=False):
            # Reflect at the actual signal boundary, including when the rest
            # of a batch is padded. Unused cells cannot leak into the features.
            j = torch.arange(-256, w + 256, device=pcm.device)[None]
            period = 2 * (lengths[:, None] - 1)
            j = j.remainder(period)
            x = pcm.gather(1, torch.minimum(j, period - j)).float()
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite waveform")
            power = (
                torch.stft(
                    x,
                    512,
                    hop_length=160,
                    win_length=400,
                    window=self.bank.window.float(),
                    return_complex=True,
                    center=False,
                )
                .abs()
                .square()
            )
            mel = (self.bank.filters.float() @ power).clamp_min(1e-7).log()
            frames = lengths[:, None] // 160 + 1
            count = SEGMENTS * 64
            t = (torch.arange(count, device=x.device).float() + 0.5) * frames / count - 0.5
            t = t.clamp_min(0).minimum((frames - 1).float())
            lo = t.long()
            hi = torch.minimum(lo + 1, frames - 1)

            def at(k):
                return mel.gather(2, k[:, None].expand(-1, 64, -1))

            feat = torch.lerp(at(lo), at(hi), (t - lo)[:, None])
            std, mean = torch.std_mean(feat, dim=(1, 2), correction=0, keepdim=True)
            y = (((feat - mean) / std.clamp_min(0.1)).clamp(-3, 3) * 42.5 + 127.5).round().byte()
            return y.unflatten(2, (SEGMENTS, 64)).transpose(1, 2).contiguous()
