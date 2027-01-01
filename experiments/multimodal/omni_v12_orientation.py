"""Infer a common image convention together with an action convention.

This module addresses only right-angle display rotations and reflections.
It estimates neither physical camera pose nor depth. All scoring uses the
same frozen image encoder, predictive world and conditional flow.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_returnpulse as pulse


def transform(x, k):
    """Map NHWC batches to NHWC. The reflection precedes the rotation."""
    assert 0 <= k < 8 and x.ndim == 4 and x.shape[1] == x.shape[2]
    x = x.flip(2) if k >= 4 else x
    return torch.rot90(x, k % 4, (1, 2)).contiguous()


def inverse(k):
    return k if k >= 4 else (-k) % 4


@torch.inference_mode()
def evidence(net, ssl, images, d):
    prev, start, end = images
    n = len(start)
    raw = ssl.encode_rgb_world(torch.cat([prev, start, end]))[1]
    full = net.vision_disreg.encode_patches(raw)
    prior, z, q = full.chunk(3, 0)
    recon = net.vision_disreg.decode_patches(full[n:])
    target = F.layer_norm(raw[n:].float(), (raw.shape[-1],))
    rec = (recon - target).abs().mean((-1, -2)).reshape(2, n).mean(0)
    vel = z - prior
    mask = torch.arange(8, device=z.device)[None, :].lt(d).float().expand(n, -1)
    bank = pulse.old.queries(d, z.device)

    def tile(x):
        return x.repeat_interleave(2 * d, dim=0)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        a, b = net.world.step_twin(tile(z), tile(vel), bank.repeat(n, 1, 1), tile(mask))
    pred = F.layer_norm(0.5 * (a + b), (z.shape[-1],)).float().reshape(n, 2 * d, *z.shape[1:])
    err, coeff, gram = pulse.old.interpret(pred, q)
    ctx = net.flow.encode_context(z, q, vel, mask, z.new_full((n,), 1 / 8), z.new_zeros(n, 4, 8))
    action = net.flow.sample(ctx, mask, k=2, steps=8)[:, :, 0, :, :d].float().mean((1, 2))
    return dict(
        recon=rec,
        still=(z - q).square().mean((1, 2)),
        errors=err,
        forward=coeff,
        energies=gram,
        inverse=action,
    )


def infer(record, d):
    assert list(record) == list(range(8))
    blocks = pulse.probes(d)
    out = []
    for item in record.values():
        fits, diag = pulse.identify(blocks, item["errors"], item["forward"], item["inverse"])
        estimate = fits["guard"]
        # Estimate error of the action that the recovered map assigns to a
        # signed command, interpolating costs between the available probes.
        u = blocks @ estimate
        signed = torch.cat([u, -u], 1).clamp_min(0)
        error = (signed * item["errors"]).sum(1) / signed.sum(1).clamp_min(1.0e-5)
        out.append(
            dict(
                map=estimate.tolist(),
                fit=diag,
                reconstruction=float(item["recon"].mean()),
                forecast=float(error.mean()),
                copy=float(item["still"].mean()),
            )
        )
    return out


def pick(rows):
    assert len(rows) == 8

    def relative(k):
        x = torch.tensor([r[k] for r in rows], dtype=torch.float64).clamp_min(1.0e-6)
        return x.log() - x[0].log()

    # Penalize a view that has low absolute motion at the expense of
    # predictability. Avoid transforming a familiar feed on weak evidence.
    reconstruction = relative("reconstruction")
    physics = relative("forecast") - 0.5 * relative("copy")
    joint = reconstruction + 0.5 * physics

    def gated(loss):
        best = int(loss.argmin())
        return best if float(loss[best]) < -0.05 else 0

    return dict(plain=0, appearance=gated(reconstruction), motion=gated(physics), joint=gated(joint))
