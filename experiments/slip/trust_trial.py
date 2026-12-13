"""Allocate prediction weight from real contact history before planning."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fiber.pro.policy import Packed

from .controller import make
from .data import OUT
from .pilot import COUNT, GROUPS, evaluate, sample
from .trust import TARGET, features, load

ROOT = Path("results/slip/trust")
TRIALS = {
    "after": ("shear", "after"),
    "hard": ("shear", "hard"),
    "soft": ("shear", "soft"),
    "confident": ("shear", "confident"),
    "visual": ("visual", "soft"),
    "first": ("visual", "after"),
}


class Select:
    """The history update in Remember has already observed the latest frame."""

    def __init__(self, base, risk, rule, packed):
        self.base = base
        self.risk = risk
        self.rule = rule
        self.packed = packed

    def solve(self, x, *args):
        wrapper = self.base.solver
        self.last = self.risk.choose(features(wrapper.total), self.rule)
        wrapper.effects.strength.view(len(x), -1).copy_(self.last)
        return self.packed.solve(x, *args)


@torch.no_grad()
def adaptive(
    tag, fit=0, batch=COUNT, device="cuda", graph=True, rectify=False, source=OUT, folder=TARGET
):
    mode, rule = TRIALS[tag]
    extended = make(
        mode, fit, batch=batch, device=device, graph=False, rectify=rectify, folder=source
    )
    p = extended.policy
    with torch.random.fork_rng(devices=[]):
        risk = load(folder / f"{mode}_0.pt", mode, device, source)
    # Keep addresses fixed while a captured CUDA graph is reused.
    effect = p.solver.effects
    effect.strength = effect.context.new_zeros((len(effect.context), 1))
    p.solver.packed = Select(p, risk, rule, Packed(p.search, p.n, graph))
    return extended


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("tags", nargs="+", choices=list(TRIALS))
    c.add_argument("--verify-only", action="store_true")
    c.add_argument("--limit", type=int, choices=range(1, GROUPS + 1), default=GROUPS)
    c.add_argument("--directory", type=Path, default=ROOT)
    args = c.parse_args()
    specs, rows = sample()
    evaluate(
        args.tags,
        specs[: args.limit],
        rows[: args.limit],
        args.directory,
        0,
        args.verify_only,
        adaptive,
    )
