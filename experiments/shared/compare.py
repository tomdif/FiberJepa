"""Score each FiberOne setting on the complete validation panel."""

from __future__ import annotations

import argparse
from pathlib import Path

from fiber.shared.control import OPTIONS, OnePolicy, load_weights

from .data import check
from .develop import OUT, evaluate


def compare(model, device, settings, history, dest, smoke):
    check(not smoke or dest is not None, "Smoke tests use scratch")
    check(len(settings) == len(set(settings)), "Duplicate setting")
    net, info = load_weights(model, smoke=smoke)
    policies = {name: OnePolicy(net, device, OPTIONS[name], info) for name in settings}
    flags = [False, True] if history == "both" else [history == "past"]
    evaluate(policies, flags, dest or OUT / model.stem, smoke)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=Path("models/shared/one_paired_0_0.pt"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--settings", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    cli.add_argument("--history", choices=["cold", "past", "both"], default="cold")
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--smoke", action="store_true")
    compare(**vars(cli.parse_args()))
