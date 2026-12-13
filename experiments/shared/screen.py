"""Compare globally fixed rules on the common validation panel."""

from __future__ import annotations

import argparse
from pathlib import Path

from fiber.shared.planner import RULES, make

from .data import check
from .develop import OUT, evaluate


def screen(model, device, settings, history, dest, smoke):
    check(not smoke or dest is not None, "Smoke tests use scratch")
    policies = {name: make(model, device, name, smoke=smoke) for name in settings}
    flags = [False, True] if history == "both" else [history == "past"]
    evaluate(policies, flags, dest or OUT / model.stem, smoke)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=Path("models/shared/shared_full_0.pt"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--settings", nargs="+", choices=RULES, default=list(RULES))
    cli.add_argument("--history", choices=["cold", "past", "both"], default="cold")
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--smoke", action="store_true")
    screen(**vars(cli.parse_args()))
