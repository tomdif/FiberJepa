"""Spatially pooled feature products as a translation-insensitive pose cue.

Location can change many pixels at once. A change in local shape can move few.
Pool products of co-located features before the model discards fine detail. The
mean-only control keeps identical parameter counts, embedding size and actions.
"""

from __future__ import annotations

from torch import nn


def collect(y, products):
    # The two halves learn distinct local feature banks. Joint translation of
    # both banks just reorders the summands if edge effects are ignored.
    a, b = y.flatten(2).chunk(2, dim=1)
    if products:
        a = a - a.mean(dim=-1, keepdim=True)
        b = b - b.mean(dim=-1, keepdim=True)
        return (a @ b.transpose(1, 2)) / y.size(-1) / y.size(-2)
    # Equal-width ablation of evidence from feature co-occurrence.
    return a.mean(-1).unsqueeze(-1) + b.mean(-1).unsqueeze(-2)


class LocalReadout(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("coherence", "mean"):
            raise ValueError(kind)
        self.products = kind == "coherence"
        self.features = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.project = nn.Sequential(
            nn.Flatten(), nn.LayerNorm(24 * 24), nn.Linear(24 * 24, 128), nn.LayerNorm(128)
        )

    def forward(self, x):
        return self.project(collect(self.features(x), self.products).float()).float()
