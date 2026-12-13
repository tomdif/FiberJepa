"""Request faster attempts from the flow by conditioning on an arrival quantile."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed
from fiber.tempo.features import encode
from fiber.tempo.timing import read_timed

from .drive import Drive


class Ask:
    def __init__(self, search, seed):
        self.search = search
        self.old = search.flow
        self.sampler = read_timed(f"models/school/tempo_timed_{seed}.pt", search.device)

    def sample(self, x, g, boxes, noise, n):
        opts = self.search.options
        if ("original" in opts and n == 7) or ("later" in opts and n == 5):
            return self.old.sample(x, g, boxes, noise, n=n)
        prob = self.search.critic(encode(x, g, boxes)).sigmoid()
        # Use the rank of each inverse proposal to cover several percentiles
        # without spending new random draws. At a branch, draw a percentile
        # using one of the coordinates in the parent sampler instead.
        k = noise.shape[1]
        if k > 1:
            mix = ((torch.arange(k, device=x.device) + 0.5) / k)[None]
        else:
            mix = noise[..., 1].sigmoid()
        lo, hi = (0.008, 0.22) if "swift" in opts else (0.055, 0.63)
        if "mean" in opts:
            lo, hi = 0.29, 0.81
        threshold = lo + (hi - lo) * mix
        when = (prob[:, None] < threshold[..., None]).float().sum(-1) + 1.0
        if "tight" in opts:
            when = (when - 1.0).clamp_min(1.0)
        if "cap" in opts and n == 7:
            when = torch.minimum(when, self.search.left.clamp_min(1))
        request = self.sampler.sample_for(x, g, boxes, noise, when, n=n)
        if "plain" in opts:
            request = request / 1.23
        if "mix" in opts and k > 1:
            direct = self.old.sample(x, g, boxes, noise, n=n)
            request = torch.where((mix < 0.5)[..., None, None], request, direct)
        return request


@torch.no_grad()
def conditioned(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Drive(policy.model, options, method, seed)
    policy.search.flow = Ask(policy.search, seed)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
