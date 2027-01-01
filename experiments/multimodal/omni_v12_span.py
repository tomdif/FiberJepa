"""Query one frozen actor at several possible times to the goal.

The same target may be almost achieved, require a single short motion, or
be far enough to require a detour. Compare the full bank of deadlines with
the same eight proposal streams conditioned on a common deadline.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_recourse as base

WIDTH = base.WIDTH
LENGTH = base.LENGTH
PREFIX = 0
KINDS = ["open", "spans", "fixed"]


def deadlines(mode, h, example):
    if mode == "spans":
        return torch.arange(1, 9, device=example.device, dtype=example.dtype) / 8
    if mode == "fixed":
        return example.new_full((8,), h / 8)
    raise ValueError("unknown horizon rule")


def replace_blocks(roots, tails, samples):
    # Replace exactly the eight manually time-scaled trajectories.
    assert roots.shape == (32, 4, 8) and tails.shape == (32, 3, 4, 8) and samples.shape == (8, 8, 4, 8)
    u = torch.cat((roots[:16], samples[:, 0], roots[24:]))
    r = torch.cat((tails[:16], samples[:, 1:4], tails[24:]))
    return u, r


def forecast(net, z, g, vel, mask, last, h, mode):
    spread = lambda x: x.expand(8, *x.shape[1:])
    masks = spread(mask)
    times = deadlines(mode, h, z)
    context = net.flow.encode_context(spread(z), spread(g), spread(vel), masks, times, spread(last))
    # Same noise calls and scales in both arms. Alternate deterministic
    # and stochastic flow proposals, with no environment-specific settings.
    options = net.flow.sample(context, masks, k=3, steps=8)
    j = torch.arange(8, device=z.device)
    return options[j, 2 * (j % 2)].float()


def predict(net, z, g, vel, mask, last, remaining, mode):
    kind = "open"
    n = WIDTH
    h = max(2, min(6, (remaining + 3) // 4))
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    u, tails = base.pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    if mode != "open":
        u, tails = replace_blocks(u, tails, forecast(net, z, g, vel, mask, last, h, mode))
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
    with torch.amp.autocast("cuda", enabled=False):
        value = base.score(z, g, sequence, unc, cmds)
    pick = int(value.argmin())
    return u[pick], dict(
        pick=int(pick),
        requested=h,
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
