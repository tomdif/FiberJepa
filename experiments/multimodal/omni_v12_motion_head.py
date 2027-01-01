"""A predictive adapter with an exact control-coordinate symmetry.

At inference the head receives four earlier pairs and an arbitrary query.
It uses inner products between and within command blocks. Consequently any
common orthogonal change of control coordinates leaves every prediction
unchanged, including permutations, flips and a larger ambient space with
zero padding. There is no table of known actuator counts or scene labels.
"""

import torch
from torch import nn
from torch.nn import functional as F


def similarities(u, v):
    return (u @ v.transpose(-1, -2)).mul(2.0).asinh().flatten(-2)


class Response(nn.Module):
    def __init__(self, center, spread, width=96):
        super().__init__()
        self.register_buffer("center", center.detach().clone().float())
        self.register_buffer("spread", spread.detach().clone().float().clamp_min(1.0e-6))
        n = len(center)
        self.pair = nn.Sequential(
            nn.Linear(48 + n, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width + 16, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2 * n),
        )

    def standardize(self, raw):
        return ((raw - self.center) / self.spread).asinh()

    def forward(self, history, changes, query):
        # All operations are query-local and symmetric in history order.
        assert history.shape[-2] == query.shape[-2] == 4 and history.shape[-1] == query.shape[-1]
        n, r = len(history), history.shape[1]
        b = query.shape[1]
        a = history[:, None].expand(n, b, r, 4, -1)
        u = query[:, :, None].expand(n, b, r, 4, -1)
        prior = self.standardize(changes)[:, None].expand(n, b, r, -1)
        interaction = similarities(u, a)
        factors = torch.cat((interaction, similarities(a, a), similarities(u, u), prior), -1)
        z = self.pair(factors)
        summary = torch.cat([z.mean(2), z.amax(2), similarities(query, query)], -1)
        mean, raw = self.head(summary).chunk(2, -1)
        return mean, -1.0 + 3.0 * torch.tanh(raw / 3.0)

    def cost(self, history, changes, query, target):
        # Query effects are predicted before any target is supplied for scoring.
        mean, lv = self(history, changes, query)
        obs = self.standardize(target)
        residual = obs[:, :, None] - mean[:, None]
        return 0.5 * (residual.square() * torch.exp(-lv[:, None]) + lv[:, None]).mean(-1)


def objective(cost):
    # Correspondences come from synchronous action / image observations.
    n, m, q = cost.shape
    assert m == q
    true = cost.diagonal(dim1=1, dim2=2).mean()
    retrieval = F.cross_entropy(
        (-5.0 * cost).reshape(n * m, q), torch.arange(m, device=cost.device).repeat(n)
    )
    return true + 0.35 * retrieval
