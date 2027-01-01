"""Cancel predicted motion that appears even at rest under no controls.

Predict the drift of a hypothetical stationary copy of the observed image.
A relative score then compares only action and velocity induced displacement
against the desired scene displacement. No adjustment to measured velocity.
Use an equally expensive spatially rolled estimate as the negative control.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_recourse as base

WIDTH = base.WIDTH
LENGTH = base.LENGTH
PREFIX = 28
KINDS = ["open", "still", "rolled"]


def difference(z, sequence, reference, kind):
    if kind == "open":
        return sequence
    assert kind in ("still", "rolled")
    drift = reference.float() - z[:, None].float()
    if kind == "rolled":
        drift = drift.roll(drift.shape[-2] // 2, -2)
    return sequence - drift


def predict(net, z, g, vel, mask, last, remaining, mode):
    kind = "open"
    n = WIDTH
    h = max(2, min(6, (remaining + 3) // 4))
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    u, tails = base.pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    repeat = lambda x: x.expand(n, *x.shape[1:])
    masks = repeat(mask)
    a, b = net.world.step_twin(repeat(z), repeat(vel), u, masks)
    p = F.layer_norm((a + b) * 0.5, (z.shape[-1],))
    future = net.flow.encode_context(p, repeat(g), p - z, masks, z.new_full((n,), max(1, h - 1) / 8), u)
    corrections = net.flow.sample(future, masks, k=1, steps=8)[:, 0, : LENGTH - 1].float()
    r = base.continue_from(tails, corrections, kind)
    pred, ta, tb = net.world.rollout_twin(p, p - z, r, masks)
    sequence = torch.cat([p[:, None], pred], 1).float()
    cmds = torch.cat([u[:, None], r], 1)
    unc = (
        (a - b).float().square().mean((1, 2)) + (ta - tb).float().square().mean((1, 2, 3)) * (LENGTH - 1)
    ) / LENGTH
    absolute = base.score(z, g, sequence, unc, cmds)
    value = absolute
    if mode != "open":
        reference, _, _ = net.world.rollout_twin(z, torch.zeros_like(vel), torch.zeros_like(cmds[:1]), mask)
        value = base.score(z, g, difference(z, sequence, reference, mode), unc, cmds)
    pick = int(value.argmin())
    return u[pick], dict(
        pick=int(pick),
        original=int(absolute.argmin()),
        extra=0 if mode == "open" else LENGTH,
        cost=value[[0, pick]].tolist(),
        correction=float((tails - corrections).square().mean()),
    )


class Planner(base.Planner):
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
        mode = self.kind if self.steps >= PREFIX else "open"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = predict(self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, mode)
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        if evt is not None:
            self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
