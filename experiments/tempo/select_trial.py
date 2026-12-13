"""Compare candidate scorers without changing the number of proposed paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.replication.design import COUNT
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .grace import DRAWS, run
from .survivors import OUT, Rerank, read

FOLDER = Path("results/tempo-select")
TRIALS = {
    "steady": dict(weight=8.0),
    "mild": dict(weight=2.5),
    "force": dict(weight=30.0),
    "wide": dict(weight=9.0, limit=32),
    "both": dict(weight=8.0, both=True),
    "launch": dict(weight=12.0, minimum=11),
    "middle": dict(weight=12.0, minimum=5, maximum=11),
    "finish": dict(weight=12.0, maximum=5),
    "time": dict(model="time", weight=8.0),
    "plain": dict(model="plain", weight=8.0),
    "single": dict(model="single", weight=8.0),
    "parity": dict(weight=0.0),
}


@torch.no_grad()
def make(
    tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False, folder=OUT, selector_seed=0
):
    p = TempoPolicy(batch, device, seed=fit, graph=False, rectify=rectify)
    s = Rerank(p.model, p.search.flow, p.search.critic)
    values = dict(minimum=1, maximum=16, limit=8, penalty=3.0, both=False, model="paired")
    values.update(TRIALS[tag])
    # Keep all random draws used to propose actions unchanged.
    with torch.random.fork_rng(devices=[]):
        s.selector = read(values.pop("model"), selector_seed, p.device, folder)
    for key, value in values.items():
        setattr(s, key, value)
    p.search = s
    p.solver = Packed(s, batch, graph)
    return Extend(p, prefix=25, corner=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TRIALS))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
