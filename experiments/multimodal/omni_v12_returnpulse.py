"""Estimate a command basis from a short sequence of pulse and return blocks.

Compare forward predictions and an inverse query of the frozen action flow
using the *observed* consequence as a short-term visual goal. Both see only
current and prior images and the actuator mask. The previous issued command
is left unknown inside the inverse model until a convention is established.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_alignment as old


def probes(d):
    return old.queries(d, "cpu")[:, 0, :d].reshape(2, d, d).transpose(0, 1).reshape(2 * d, d)


@torch.inference_mode()
def readout(net, ssl, previous, start, end, d):
    n = len(start)
    raw = ssl.encode_rgb_world(torch.cat([previous, start, end]))[1]
    prior, z, q = net.vision_disreg.encode_patches(raw).chunk(3, 0)
    vel = z - prior
    mask = torch.arange(8, device=z.device)[None, :].lt(d).float().expand(n, -1)
    bank = old.queries(d, z.device)

    def tile(x):
        return x.repeat_interleave(2 * d, dim=0)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        a, b = net.world.step_twin(tile(z), tile(vel), bank.repeat(n, 1, 1), tile(mask))
    pred = F.layer_norm(0.5 * (a + b), (z.shape[-1],)).float().reshape(n, 2 * d, *z.shape[1:])
    err, coeff, gram = old.interpret(pred, q)
    ctx = net.flow.encode_context(z, q, vel, mask, z.new_full((n,), 1 / 8), z.new_zeros(n, 4, 8))
    action = net.flow.sample(ctx, mask, k=2, steps=8)[:, :, 0, :, :d].float().mean((1, 2))
    return dict(errors=err, forward=coeff, energies=gram, inverse=action)


def identify(blocks, errors, forward, inverse):
    d = blocks.shape[-1]
    assert blocks.shape == forward.shape == inverse.shape == (2 * d, d)
    x = F.normalize(blocks, dim=1)
    a, b = errors.chunk(2, dim=1)
    y = F.normalize(forward, dim=1) * 0.5 + F.normalize(b - a, dim=1) * 0.5
    inv = F.normalize(inverse, dim=1)
    matrix = lambda r: x.T @ r * 0.5
    left, right = matrix(y), matrix(inv)
    mean = (left + right) * 0.5
    I = torch.eye(d, dtype=mean.dtype)
    wire = old.nearest_signed(mean)
    continuous = old.polar(mean + 0.025 * I)
    gap = float(((continuous - wire) * mean).sum() / mean.abs().amax(1).sum().clamp_min(1.0e-5))
    alt = continuous if gap > 0.08 else wire
    support = [float(((alt - I) * e).sum() / d) for e in (left, right)]
    gate = min(support) > 0.05 and sum(support) > 0.36
    return dict(
        identity=I,
        forward=old.nearest_signed(left),
        inverse=old.nearest_signed(right),
        fused=wire,
        rotation=continuous,
        guard=alt if gate else I,
    ), dict(forward=left.tolist(), inverse=right.tolist(), gap=gap, support=support, changed=bool(gate))
