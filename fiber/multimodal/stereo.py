"""Causal 48 kHz stereo features for short, synchronized robot recordings."""

import torch
from torch import nn
from torch.nn import functional as F


def filters(bands, lo, hi):
    mel = 2595 * torch.log10(1 + torch.tensor([lo, hi]) / 700)
    edges = 700 * (10 ** (torch.linspace(mel[0], mel[1], bands + 2) / 2595) - 1)
    freq = torch.linspace(0, 24000, 513)
    a, b, c = (x[:, None] for x in (edges[:-2], edges[1:-1], edges[2:]))
    weights = torch.minimum((freq - a) / (b - a), (c - freq) / (c - b)).clamp_min(0)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)


class StereoFeatures(nn.Module):
    """Encode 400 ms of audio *ending before* the forecast origin.

    Accept [batch,2,19200] normalized audio at 48 kHz, microphone 0 first.
    Plane one contains mel energy. Plane two holds phase-weighted delay
    correlations at lags -20..20, 20 band level ratios and three level
    statistics. These give a spatial cue without an estimated position.
    No data, scaling, or padding is shared across examples or episodes.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(600))
        self.register_buffer("mel", filters(64, 100.0, 13500.0))
        self.register_buffer("band", filters(20, 300.0, 12500.0))
        frequency = torch.linspace(0, 24000, 513)
        self.register_buffer("passband", (frequency >= 300) & (frequency <= 14000))

    @torch.no_grad()
    def forward(self, pcm):
        if pcm.ndim != 3 or pcm.shape[1:] != (2, 19200) or not pcm.is_floating_point():
            raise ValueError("Expected [batch,2,19200] at 48 kHz")
        if not torch.isfinite(pcm).all():
            raise ValueError("Nonfinite waveform")
        with torch.autocast(device_type=pcm.device.type, enabled=False):
            x = pcm.float()
            x = x - x.mean(-1, keepdim=True)
            chunks = F.pad(x, (150, 150)).unfold(-1, 600, 300)
            z = torch.fft.rfft(chunks * self.window, n=1024)
            power = z.abs().square()
            energy = (power.mean(1) @ self.mel.T).clamp_min(1e-10).log()
            scale, center = torch.std_mean(energy, dim=(1, 2), correction=0, keepdim=True)
            energy = (energy - center) / scale.clamp_min(0.2) / 3.0
            # Generalized cross-correlation with phase transform (GCC-PHAT).
            cross = z[:, 0] * z[:, 1].conj()
            cross = self.passband * cross / cross.abs().clamp_min(1e-6)
            corr = torch.fft.irfft(cross, n=1024)
            lags = torch.cat((corr[:, :, -20:], corr[:, :, :21]), -1) * 4.0
            bands = (power @ self.band.T).clamp_min(1e-9).log()
            levels = (bands[:, 0] - bands[:, 1]) / 4.0
            loud = power.mean(-1).clamp_min(1e-10).log()
            left, right = loud.unbind(1)
            overall = torch.stack(
                ((left + 5.0) / 12.0, (right + 5.0) / 12.0, (left - right) / 3.0), -1
            )
            spatial = torch.cat((lags, levels, overall), -1)
            both = torch.stack((energy, spatial), -1).transpose(1, 2)
            return (127.5 * (1.0 + both.clamp(-1, 1))).round().byte().contiguous()
