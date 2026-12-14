"""Sample independent scalar dynamics without loading measurements or labels."""

from __future__ import annotations

import math

import torch

from fiber.multimodal.dynamics import STEPS, WINDOW


def sample(n, generator, *, dimensions=1, device=None):
    """Random smooth, periodic, mean-reverting, intermittent and noisy histories.

    Generate the whole path, then split it. No normalization based on the
    future enters the network. Each multivariate example can also share
    changes across a random subset of coordinates.
    """
    device = generator.device if device is None else device
    b = n * dimensions
    length = WINDOW + max(STEPS)
    t = torch.arange(length, device=device)[None].float()

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=device)

    def noise(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    def timescale(low, high, k=1):
        return low * torch.exp(rand(b, k) * math.log(high / low))

    # Oscillations with a second harmonic, variable phase and occasional rectification.
    period = timescale(3, 128, 3)
    phase = math.tau * (t[:, None, :] / period[:, :, None] + rand(b, 3, 1))
    wave = phase.sin() + (phase * 2 + rand(b, 3, 1) * math.tau).sin() * noise(b, 3, 1) * 0.3
    wave = (noise(b, 3, 1) * wave).sum(1) * 0.6
    wave = torch.where(rand(b, 1) < 0.18, wave.clamp_min(0), wave)

    # Random walk and AR(1) with a stationary Gaussian starting value.
    walk = noise(b, length).cumsum(1) / math.sqrt(length)
    innovations = noise(b, length)
    life = timescale(0.32, 64)
    alpha = torch.exp(-1 / life)
    first = (1 - alpha.square()).sqrt()
    # Causal convolution in the time domain. Small directional signs permit alternating series.
    dist = t[:, :, None] - t[:, None, :]
    sign = torch.where(rand(b, 1) < 0.08, -1.0, 1.0)
    weight = (alpha * sign)[:, None, :] ** dist.clamp_min(0)
    weight = weight.masked_fill(dist < 0, 0)
    innovation = torch.cat((innovations[:, :1], innovations[:, 1:] * first), 1)
    ar = (weight @ innovation[:, :, None])[:, :, 0]
    # A smooth integrated component of varying curvature.
    smooth = ar.cumsum(-1) / (life * length).sqrt()
    trend = noise(b, 1) * (t / length - 0.5) + noise(b, 1) * (t / length - 0.5).square()

    # Renewal events. Between events the last amplitude persists or decays exponentially.
    events = rand(b, length) < 1 / timescale(1.5, 45)
    events[:, 0] = True
    latest = (t.long() * events.long()).cummax(1).values
    level = noise(b, length).gather(1, latest)
    level = torch.where(rand(b, 1) < 0.5, level, level.clamp_min(0))
    pulse = level * torch.exp(-(t - latest) / timescale(0.2, 512))
    # Independent amplitudes and a dominant, uniformly chosen component.
    components = torch.stack((wave, walk, ar, smooth, trend, pulse), 1)
    amplitude = rand(b, 6).pow(3)
    choice = torch.randint(0, 6, (b, 1), generator=generator, device=device)
    amplitude = amplitude.scatter_add(1, choice, rand(b, 1) * 1.5 + 0.5)
    signal = (components * amplitude[:, :, None]).sum(1)
    signal += noise(b, length) * timescale(0.001, 0.6)
    # Rare impulses, quantized readouts and isolated level shifts.
    signal += (rand(b, length) < 0.012) * noise(b, length) * rand(b, 1).square()
    signal += (t > rand(b, 1) * length) * noise(b, 1) * (rand(b, 1) < 0.3)
    step = timescale(0.01, 0.45)
    signal = torch.where(rand(b, 1) < 0.15, torch.round(signal / step) * step, signal)
    if dimensions > 1:
        shared = signal.reshape(n, dimensions, length)[:, :1].expand(-1, dimensions, -1)
        signal = signal + shared.reshape(b, length) * noise(b, 1) * (rand(b, 1) < 0.45)
    signal = timescale(0.15, 1.8) * signal + noise(b, 1)
    # Vary both context length and missing observations. Always retain the current measurement.
    ticks = t[:, :WINDOW].expand(b, -1) + 1 - WINDOW
    length_kept = torch.randint(2, WINDOW + 1, (b, 1), generator=generator, device=device)
    length_kept = torch.where(rand(b, 1) < 0.5, WINDOW, length_kept)
    valid = (ticks > -length_kept) & (rand(b, WINDOW) >= rand(b, 1).pow(3) * 0.4)
    valid[:, -2:] = True
    return (
        signal[:, :WINDOW],
        valid,
        ticks,
        signal[:, torch.tensor(STEPS, device=device) + WINDOW - 1],
    )
