"""Use complex rotations as a training target for increments in action space.

The same frequency bank applies to every control. A rotated embedding at the
start predicts its value at the end of a logged motion. This is an auxiliary
hypothesis about local controllability, not an assumption that the physics is
globally additive. No test-time angle or gripper labels are available.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_path import train


def rotate(v, angle):
    x, y = v.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def alignment(start, end, action_sum, rates):
    phase = action_sum[..., None] * rates
    predicted = rotate(start, phase)
    return 0.5 * (predicted - end).square().sum(-1)


class PhaseReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.axes = d
        self.register_buffer("rates", torch.tensor([0.125, 0.25, 0.5, 1.0]))
        self.readout = nn.Linear(256, d * len(self.rates) * 2)
        with torch.no_grad():
            self.readout.weight.mul_(0.15)
            self.readout.bias.view(-1, 2)[:, 0].fill_(1.0)
            self.readout.bias.view(-1, 2)[:, 1].zero_()

    def loss(self, codes, path, gap, kind):
        with torch.autocast(device_type=codes.device.type, enabled=False):
            z = self.readout(codes.float()).reshape(len(path), 3, self.axes, len(self.rates), 2)
            z = F.normalize(z, dim=-1, eps=1e-5)
            a, b, c = z.unbind(1)
            sums = path.float().cumsum(1)
            prefix = sums[:, 5]
            total = sums[torch.arange(len(gap), device=gap.device), gap - 1]
            local = alignment(a, b, prefix, self.rates)
            long = alignment(a, c, total, self.rates)
            remainder = alignment(b, c, total - prefix, self.rates)
            # Emphasize short intervals. Saturation and contact can invalidate long sums.
            return (0.5 * local + 0.25 * long + 0.25 * remainder).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/cube/index.json"))
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight", type=float, default=0.45)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.set_defaults(kind="phase")
    train(p.parse_args(), readout=PhaseReadout, source=Path(__file__))
