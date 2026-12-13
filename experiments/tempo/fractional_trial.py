"""Keep the planner fixed while changing the interpretation of mixed edge pixels."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.replication.design import COUNT
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .fractional import sensor
from .grace import DRAWS, run

TRIALS = ("baseline", "edge", "compass", "trim", "blend", "slopes", "soft", "hard", "lines")
FOLDER = Path("results/tempo-fractional")


def make(tag, fit, device="cuda", batch=COUNT, graph=True, rectify=False):
    p = TempoPolicy(batch, device, seed=fit, graph=graph, rectify=rectify)
    p.sensor = sensor(p.device, tag)
    return Extend(p, prefix=25, corner=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=TRIALS)
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()), factory=make)
