"""Compare complete strategies across all four development environments."""

from __future__ import annotations

import argparse
from pathlib import Path

from fiber.shared.passage import Passage, Search
from fiber.shared.tracker import PROBES, Plan, load

from .data import check
from .develop import OUT, evaluate
from .settings import TRIALS

RULES = {**PROBES, **TRIALS}


def run(model, device, settings, history, dest, smoke):
    check(not smoke or dest is not None, "Use scratch")
    net, info = load(model)
    policies = {}
    for name in settings:
        cls = Passage if isinstance(RULES[name], Search) else Plan
        policies[name] = cls(net, device, RULES[name], info)
    flags = [False, True] if history == "both" else [history == "past"]
    evaluate(policies, flags, dest or OUT / model.stem, smoke)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--settings", nargs="+", choices=RULES, required=True)
    cli.add_argument("--history", choices=("cold", "past", "both"), default="cold")
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--smoke", action="store_true")
    run(**vars(cli.parse_args()))
