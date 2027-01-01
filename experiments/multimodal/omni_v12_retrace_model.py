"""Predict the spatial effects of reversing commands, from one RGB frame.

Use one model for all sources, no source codes or action counts. The
reversal target is a contrast between branches relative to a neutral one.
No identity, motion or reversibility assumption enters the target.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def targets(g):
    """Return patch mean square change at 8, coast at 24, retrace at 24."""
    assert g.shape == (5, 6, 112, 112, 3) and g.dtype == np.uint8
    assert np.array_equal(g[[1, 3], :2], g[[2, 4], :2])
    # Sum squares as integers, rescale once. Each target averages both polarities.
    b = g[[[1, 3], [1, 3], [2, 4]], [[1], [5], [5]]].astype(np.int32)
    ctrl = g[0, [1, 5, 5]].astype(np.int32)
    both = (b - ctrl[:, None]) ** 2
    total = both.reshape(3, 2, 16, 7, 16, 7, 3).sum((1, 3, 5, 6), dtype=np.int64)
    return (total * (1.0 / (2 * 7 * 7 * 3 * 255**2))).astype(np.float32)


def weights(y):
    assert y.ndim == 4 and y.shape[1:] == (3, 16, 16)
    a, b, c = y.flatten(2).unbind(1)
    w = (b + c) / (b + c).sum(1, keepdim=True).clamp_min(1.0e-9)
    sign = (b - c) / (b + c).clamp_min(1.0e-12)
    mass = a / a.sum(1, keepdim=True).clamp_min(1.0e-9)
    return w, sign, mass


def assess(pred, y):
    # Per-image centering below is for measurement only. It removes
    # advantages due to predicting a single global score for an image.
    w, v, mass = weights(y)
    z = pred[:, 0].float().flatten(1).tanh()
    activity = pred[:, 1].float().flatten(1).log_softmax(1)
    avg = lambda x: (w * x).sum(1)
    err = avg((z - v).square())
    const = avg((v - avg(v)[:, None]).square())
    spatial = err - avg(z - v).square()
    shifted = z.roll(128, 1) - v
    alt = avg(shifted.square()) - avg(shifted).square()
    ce = -(activity * mass).sum(1)
    moved = -(activity.roll(128, 1) * mass).sum(1)
    return torch.stack([err, const, spatial, alt, ce, moved], 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def conv(i, o, k=3, stride=1):
            return nn.Sequential(
                nn.Conv2d(i, o, k, stride, padding=k // 2, bias=False), nn.GroupNorm(4, o), nn.SiLU()
            )

        self.fine = nn.Sequential(conv(3, 16, 5, 2), conv(16, 32), nn.AvgPool2d(2), conv(32, 48))
        self.near = nn.Sequential(conv(48, 64), conv(64, 64))
        self.context = nn.Sequential(nn.AvgPool2d(2), conv(64, 64), conv(64, 64), conv(64, 64))
        self.read = nn.Sequential(conv(48 + 64 + 64, 64), conv(64, 32, 1), nn.Conv2d(32, 2, 1))

    def forward(self, x):
        assert x.ndim == 4 and x.shape[1:] == (112, 112, 3)
        z = x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        a = self.fine(z)
        b = self.near(a)
        c = F.interpolate(self.context(b), size=b.shape[-2:], mode="bilinear", align_corners=False)
        return F.adaptive_avg_pool2d(self.read(torch.cat([a, b, c], 1)), (16, 16))
