"""Anticipate the next visual decision inside a frozen visual dynamics model.

Each action is a four-command block. Half the roots come from a conditional
flow, a quarter change its timing, and a quarter are smooth signed exploration.
For every root, ask the same conditional flow what it would do on seeing
the predicted outcome. Compare against keeping the original plan and
against permuting these corrections between different imagined outcomes.
All three evaluate the same number of conditional flows and world steps.
"""

import numpy as np
import torch
from torch.nn import functional as F

WIDTH = 32
LENGTH = 4
KINDS = ["direct", "open", "feedback", "permuted"]


def pool(samples, last, mask, noise):
    # samples [16,8,4,8]. Intervene on the first block, then compare continuations.
    assert samples.shape == (16, 8, 4, 8) and noise.shape == (4, 2, 8)
    z = samples[0]
    u = z[0]
    v = z.flatten(0, 1)
    pulse = u.clone()
    pulse[2:] = 0
    tempo = torch.stack(
        [u * 0.5, u * 1.7, u * 0, pulse, -last.flip(0) * 0.7, v[::2][:4] * 1.5, v[::3][:4] * 2, z[1]]
    )
    grid = torch.linspace(0.0, 1.0, 4, device=u.device, dtype=u.dtype)[:, None]
    wide = noise[:, :1] * (1 - grid) + noise[:, 1:] * grid
    roots = torch.cat([samples[:, 0], tempo, wide, -wide], 0).clamp(-1.0, 1.0) * mask
    tails = torch.cat([samples[:, 1:LENGTH], samples[:1, 1:LENGTH].expand(16, -1, -1, -1)], 0) * mask
    return roots, tails


def continue_from(tails, corrections, kind):
    assert kind in KINDS[1:]
    if kind == "open":
        return tails
    if kind == "permuted":
        corrections = corrections.roll(WIDTH // 2, 0)
    return 0.25 * tails + 0.75 * corrections


def score(z, g, pred, uncertainty, commands):
    w = (z - g).square().mean(-1)
    w = 0.20 + 0.80 * w / w.mean().clamp_min(1.0e-5)
    d = ((pred - g).square().mean(-1) * w).mean(-1)
    jitter = commands.flatten(1, 2).diff(dim=1).square().mean((1, 2))
    return d.amin(1) + 0.25 * d[:, -1] + 0.08 * d.mean(1) + 0.25 * uncertainty + 0.008 * jitter


def predict(net, z, g, vel, mask, last, remaining, kind):
    assert kind in KINDS
    n = WIDTH
    h = max(2, min(6, (remaining + 3) // 4))
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    if kind == "direct":
        return samples[0, 0], None
    u, tails = pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    repeat = lambda x: x.expand(n, *x.shape[1:])
    masks = repeat(mask)
    a, b = net.world.step_twin(repeat(z), repeat(vel), u, masks)
    p = F.layer_norm((a + b) * 0.5, (z.shape[-1],))
    future = net.flow.encode_context(p, repeat(g), p - z, masks, z.new_full((n,), max(1, h - 1) / 8), u)
    corrections = net.flow.sample(future, masks, k=1, steps=8)[:, 0, : LENGTH - 1].float()
    r = continue_from(tails, corrections, kind)
    pred, ta, tb = net.world.rollout_twin(p, p - z, r, masks)
    sequence = torch.cat([p[:, None], pred], 1).float()
    cmds = torch.cat([u[:, None], r], 1)
    unc = (
        (a - b).float().square().mean((1, 2)) + (ta - tb).float().square().mean((1, 2, 3)) * (LENGTH - 1)
    ) / LENGTH
    value = score(z, g, sequence, unc, cmds)
    pick = int(value.argmin())
    return u[pick], dict(
        pick=int(pick),
        cost=value[[0, pick]].tolist(),
        correction=float((tails - corrections).square().mean()),
    )


class Planner:
    def __init__(self, net, ssl, kind):
        self.net, self.ssl, self.kind = net, ssl, kind
        self.events = []
        self.steps = 0

    def encode(self, x):
        return self.net.vision_disreg.encode_patches(
            self.ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(x)))[1]
        )

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
            self.previous = z
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = predict(
                self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, self.kind
            )
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        if evt is not None:
            self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
