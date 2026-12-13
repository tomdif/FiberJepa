"""Compare contact proposals on the original RGB development starts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .grace import DRAWS, run
from .impact import Propose, read

FOLDER = Path("results/tempo-impact")
CHOICES = {
    "tempo": None,
    "impact": {},
    "prefix": {"suffix": False},
    "mix": {"fraction": 0.5, "suffix": False},
    "fast": {"fraction": 0.5, "suffix": False, "rush": 0.30},
    "straight": {"straight": True},
    "rest": {"boost": 1.0},
    "hard": {"boost": 1.44, "rush": 0.17},
    "far": {"fraction": 0.5, "suffix": False, "gate": "far"},
    "ahead": {"fraction": 0.5, "suffix": False, "gate": "ahead"},
    "long": {"fraction": 0.5, "suffix": False, "gate": "long"},
    "aside": {"fraction": 0.5},
}


@torch.no_grad()
def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    option = CHOICES[tag]
    if option is not None:
        p.search.flow = Propose(p.search.flow, read(fit, p.device), p.model.kernel, **option)
    p.solver = Packed(p.search, batch, graph)
    return Extend(p, prefix=25, corner=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(CHOICES))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
