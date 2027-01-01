"""Combine direct inverse predictions for multiple times to the same goal.

Use an invariant summary of the commands and visual changes, without a
scene identifier. Predictions never receive realized next states. Those
enter only when supervising the chooser on an existing training replay.
"""

import torch
from torch import nn
from torch.nn import functional as F

K = 20
NCTX = 9


def library(flow, z, g, velocity, last, mask):
    n = len(z)
    assert g.shape == z.shape == velocity.shape and last.shape == (n, 4, 8) and mask.shape == (n, 8)
    repeat = lambda a: a.repeat_interleave(NCTX, 0)
    times = z.new_tensor([1, 2, 3, 4, 5, 6, 7, 8, 1]).repeat(n) / 8
    # The ninth request is an instruction to remain where we are.
    goals = torch.cat([g[:, None].expand(-1, 8, -1, -1), z[:, None]], 1).flatten(0, 1)
    ctx = flow.encode_context(repeat(z), goals, repeat(velocity), repeat(mask), times, repeat(last))
    # First sample follows zero-noise flow. Second is the learned mean.
    y = flow.sample(ctx, repeat(mask), k=2, steps=8)[:, :, 0].float().reshape(n, 18, 4, 8)
    return torch.cat([y, -last.flip(1)[:, None], torch.zeros_like(last)[:, None]], 1) * mask[:, None, None]


def summary(z, g, velocity, commands, last):
    # The ordering of controls and their choice of orthonormal basis
    # disappear from these features, including the number of padded axes.
    assert commands.shape == (len(z), K, 4, 8)
    features = []
    for delta in (z - g, velocity):
        energy = delta.float().square().mean(-1)
        features.extend([energy.mean(-1), energy.topk(12, -1).values.mean(-1), energy.amax(-1)])
    gram_inputs = torch.cat([commands, last[:, None]], 1)
    mean = gram_inputs.mean(2)
    slope = gram_inputs[:, :, 3] - gram_inputs[:, :, 0]
    basis = torch.cat([mean, slope], 1)
    gram = basis @ basis.transpose(1, 2)
    speed = gram_inputs.diff(dim=2).square().sum(-1).mean(-1)
    a = torch.stack(features, 1)
    return torch.cat([(10 * a).asinh(), (2 * gram.flatten(1)).asinh(), (2 * speed).asinh()], 1)


WIDTH = 6 + (2 * (K + 1)) ** 2 + K + 1


class Chooser(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, K),
        )

    def forward(self, summary):
        return self.layers(summary.float())


def mix(logits, commands):
    assert commands.shape == (len(logits), K, 4, 8)
    return (logits.softmax(-1)[:, :, None, None] * commands).sum(1).clamp(-1.0, 1.0)


def loss(logits, commands, target, cost, kind):
    action = mix(logits, commands)
    denom = 0.10 + target.square().sum(-1).mean(-1)
    imitation = ((action - target).square().sum(-1).mean(-1) / denom).mean()
    if kind == "recorded":
        return imitation
    if kind != "predicted":
        raise ValueError("unknown objective")
    # Add future scores only as supervision. Remove common residual
    # energy so that adding a constant to every proposal cannot matter.
    rms = cost.std(-1, keepdim=True, unbiased=False).clamp_min(1.0e-5)
    distribution = F.softmax(-2 * (cost - cost.mean(-1, keepdim=True)) / rms, -1)
    return imitation + 0.25 * F.kl_div(F.log_softmax(logits, -1), distribution, reduction="batchmean")
