"""Restore a longer look-ahead after the original deadline.

This optional controller responds to a missed entry time or repeated
near-contact with both adjacent sides of the table. The corner routine is
experimental. Strict 25-command results use TempoPolicy without this wrapper.
"""

from __future__ import annotations

import torch

from .ratchet import Ratchet


def recovery_rule(n, device):
    return Ratchet(
        n,
        device,
        rate=0.045,
        target=0.35,
        limit=18,
        feedback=0.024,
        bias=2.5,
        width=7.8,
        repeat=True,
        duration=54,
        slip=6.0,
        stop_gap=12.0,
        tight=6.1,
        latest=14,
    )


class Extend:
    """Keep the first `prefix` decisions exactly. Add time only after that."""

    def __init__(self, policy, *, prefix=25, final=100, corner=False):
        if prefix < 16 or final < max(25, prefix):
            raise ValueError("The original deadline must fit inside the episode")
        self.policy = policy
        self.prefix = prefix
        self.final = final
        self.corner = corner

    def __getattr__(self, name):
        return getattr(self.policy, name)

    @torch.no_grad()
    def reset(self, goal):
        p = self.policy
        p.entry = 16
        p.reset(goal)
        self.rule = recovery_rule(p.n, p.device) if self.corner else None
        self.override = torch.zeros(p.n, device=p.device, dtype=torch.bool)

    @torch.no_grad()
    def act(self, image):
        p = self.policy
        if p.tick >= self.final:
            raise RuntimeError("Extended episode finished")
        extend = p.tick >= self.prefix
        if extend:
            p.entry = min(p.tick + 14, self.final - 9)
        u = p.act(image)
        if extend and self.rule is not None:
            u, self.override = self.rule.command(
                p.xyz, p.goal, p.geometry[:, 2:10], p.model.kernel, u, p.braking
            )
            p.warm.masked_fill_(self.override[:, None, None, None], 0)
            p.u = u
        return u
