"""A shared visual set encoder and query-conditioned JEPA predictor.

Inputs are registered RGB and calibrated illumination, with one reference
exposure. No type of scene, physical height or action label is required.
The frozen visual encoder remains usable for its original command tasks.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

D = 64
C = 48


def directions(commands):
    out = []
    for k, angle in commands:
        az = k * math.pi / 2
        el = math.radians(angle)
        if not 0 < angle < 90:
            raise ValueError("Invalid light elevation")
        out.append([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    return torch.tensor(out, dtype=torch.float32)


def features(encoder, ref, lit):
    """Spatial response relative to the same surface under overhead lighting.

    All normalization is per exposure, never estimated across the view set.
    The identical front end produces context and stop-gradient targets.
    """
    if ref.ndim != 4 or lit.ndim != 5 or ref.shape != lit[:, 0].shape or ref.shape[-1] != 3:
        raise ValueError("Expected matching reference and light captures")
    b, n = lit.shape[:2]
    ratio = (lit.float() + 5.0) / (ref[:, None].float() + 5.0) * 200.0
    x = F.interpolate(
        ratio.flatten(0, 1).permute(0, 3, 1, 2), size=(112, 112), mode="bilinear", align_corners=False
    )
    x = (x.round().clamp(0, 255) / 127.5 - 1.0).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        cnn = encoder.cnn[:3]
        y = cnn(x).float()
        flat = cnn(torch.full_like(x[:1], 200.0 / 127.5 - 1.0)).float()
    return (y - flat).unflatten(0, (b, n))


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(6, C),
            nn.SiLU(),
            nn.Conv2d(C, C, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(6, C),
            nn.SiLU(),
            nn.Conv2d(C, C, 1),
        )

    def forward(self, x):
        return x + self.body(x)


class Illuminate(nn.Module):
    """One ordered spatial grid, independent of the order of observations."""

    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(D, C, 1)
        self.pose = nn.Sequential(nn.Linear(3, 96), nn.SiLU(), nn.Linear(96, 2 * C))
        self.observe = nn.Sequential(nn.SiLU(), nn.Conv2d(C, C, 3, padding=1), nn.SiLU(), nn.Conv2d(C, C, 1))
        self.merge = nn.Sequential(nn.Conv2d(2 * C, C, 1), Block(1), Block(2), Block(3))
        self.query = nn.Sequential(nn.Linear(3, 96), nn.SiLU(), nn.Linear(96, 2 * C))
        self.predict = nn.Sequential(Block(2), Block(1), nn.Conv2d(C, D, 1))

    def fuse(self, views, light):
        if views.ndim != 5 or views.shape[1] == 0 or light.shape != (*views.shape[:2], 3):
            raise ValueError("One light vector for each context view required")
        x = self.reduce(views.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        a, b = self.pose(light.flatten(0, 1)).chunk(2, 1)
        y = self.observe(x * (1 + a[:, :, None, None]) + b[:, :, None, None]).unflatten(0, views.shape[:2])
        return self.merge(torch.cat([y.mean(1), y.amax(1)], 1).contiguous(memory_format=torch.channels_last))

    def forecast(self, scene, light):
        if light.shape != (len(scene), 3):
            raise ValueError("One query per scene required")
        a, b = self.query(light).chunk(2, 1)
        return self.predict(scene * (1 + a[:, :, None, None]) + b[:, :, None, None])

    def forward(self, views, light, query):
        return self.forecast(self.fuse(views, light), query)
