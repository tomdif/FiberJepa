"""Generate a possible initial history using the shared actor itself.

No previous dataset command is supplied. Hold the planner's random
stream fixed. The context-only and pool-only controls isolate the two
ways in which the previous block can affect candidate generation.
"""

from unittest.mock import patch

import torch

from . import omni_v12_recourse as base

KINDS = ["empty", "proposed", "opposite", "scrambled", "context", "pool"]


def condition(kind, action, sign):
    assert kind in KINDS and action.ndim == 3 and action.shape[1:] == (4, 8)
    assert sign.shape == (len(action), 1, 8)
    blank = torch.zeros_like(action)
    if kind == "empty":
        return blank, blank
    if kind == "context":
        return action, blank
    if kind == "pool":
        return blank, action
    x = {"proposed": action, "opposite": -action, "scrambled": action * sign}[kind]
    return x, x


def anchor(net, z, g, mask):
    with torch.random.fork_rng(devices=[z.device.index] if z.is_cuda else []):
        ctx = net.flow.encode_context(
            z, g, torch.zeros_like(z), mask, z.new_full((1,), 0.75), z.new_zeros(1, 4, 8)
        )
        u = net.flow.sample(ctx, mask, k=2, steps=8)[:, 0, 0].float() * mask[:, None]
        sign = torch.randint(2, (len(u), 1, 8), device=u.device) * 2.0 - 1.0
        return u, sign


class Planner(base.Planner):
    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert self.kind in KINDS
        z = self.encode(x)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        if not self.steps:
            self.g = self.encode(g)
            self.previous = z
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            if self.steps:
                cmd, evt = base.predict(
                    self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, "open"
                )
            else:
                u, sign = anchor(self.net, z, self.g, mask)
                ctx, bank = condition(self.kind, u, sign)
                original = base.pool

                def substitute(samples, last, active, noise):
                    return original(samples, bank[0], active, noise)

                with patch.object(base, "pool", substitute):
                    cmd, evt = base.predict(self.net, z, self.g, z - self.previous, mask, ctx, 50, "open")
                evt.update(
                    anchor=u[0, :, :axes].tolist(),
                    sign=sign[0, 0, :axes].tolist(),
                    context=ctx[0, :, :axes].tolist(),
                    bank=bank[0, :, :axes].tolist(),
                )
        self.events.append(evt)
        self.steps += 4
        self.previous = z
        self.last = cmd[None].float()
        return self.last[:, :, :axes].contiguous().cpu().numpy()
