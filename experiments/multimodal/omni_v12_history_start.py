"""Initialize a shared JEPA from the preceding commands only, with no preceding images."""

from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import omni_v12_coverage_bank as bank

base = bank.base
speed = bank.speed
KINDS = ["open", "recent", "negated", "motion"]
EXTRA = 0


def history(commands, axes, kind):
    assert commands.shape == (5, axes) and 1 <= axes <= 8 and kind in KINDS
    u = F.pad(commands.float(), (0, 8 - axes))
    if kind == "open":
        return torch.zeros_like(u)
    if kind == "negated":
        return -u
    return u


def contrast(net, z, mask, commands):
    """Approximate the velocity contributed by the previous actions at the current image."""
    a = torch.stack([commands[:4], commands[1:], commands.new_zeros(4, 8)])
    cur = z.expand(3, -1, -1)
    x, y = net.world.step_twin(cur, torch.zeros_like(cur), a, mask.expand(3, -1))
    p = F.layer_norm((x + y) * 0.5, (z.shape[-1],)).float()
    return (0.5 * (p[0] + p[1]) - p[2])[None].to(z.dtype)


class Planner(bank.Planner):
    def __init__(self, net, ssl, kind, commands):
        assert kind in KINDS
        super().__init__(net, ssl, "open")
        self.mode = kind
        self.commands = commands.copy()
        self.initial = None

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.steps:
            return super().plan(x, g, axes)
        policy = base.predict

        def prepare(net, z, goal, vel, mask, last, remaining, strategy):
            assert strategy == "open" and remaining == 50
            given = history(torch.as_tensor(self.commands, device=z.device), axes, self.mode)
            u = given[None, 1:]
            v = contrast(net, z, mask, given) if self.mode == "motion" else vel
            self.initial = dict(
                input=given.tolist(),
                rms=float(v.float().square().mean().sqrt()),
                extra=3 if self.mode == "motion" else 0,
            )
            return policy(net, z, goal, v, mask, u, remaining, strategy)

        with patch.object(base, "predict", prepare):
            a = super().plan(x, g, axes)
        assert self.initial is not None
        return a
