"""Command exchange along a bounded equal-response fiber."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed
from fiber.tempo.transport import early, rebalance

from .drive import Drive


class Exchange(Drive):
    def perturb(self, a, count, sigma):
        q = super().perturb(a, count, sigma)
        if count == 48 and "warm" not in self.options:
            return q
        n = a.shape[1]
        j = 32 if count == 48 else 88
        if "blend" in self.options:
            j = 16 if count == 48 else 48
        parent = a.repeat(1, j // n, 1, 1)
        proposal = q[:, n : n + j]
        length = self.h - 2
        prefix = torch.full_like(parent[..., 0, 0], length)
        if "shorten" in self.options:
            short = (self.left - 2.0).clamp(2.0, length)
            prefix = torch.where(self.samples[:, :j, 0] < 0.60, short, prefix)
        if "kick" in self.options:
            frac = (0.15 + 0.8 * self.samples[:, :j, 1])[..., None, None]
            quick = early(parent, frac, prefix)
            proposal = torch.where(
                self.samples[:, :j, 2, None, None] < 0.63,
                quick + (proposal - parent) * 0.33,
                proposal,
            )
        chosen = rebalance(parent, proposal, prefix)
        return torch.cat((q[:, :n], chosen, q[:, n + j :]), 1)


@torch.no_grad()
def exchanged(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Exchange(policy.model, options, method, seed)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
