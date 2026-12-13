"""Turn two 224-pixel images into the first command of a 25-command trial."""

from __future__ import annotations

import argparse

import torch

from examples.contour import image
from fiber.tempo.controller import TempoPolicy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--trace", action="store_true", help="Build a one-thread CPU trace before reset"
    )
    cli.add_argument("--skip-braked", action="store_true", help="Omit search when already braking")
    args = cli.parse_args()
    policy = TempoPolicy(seed=0)
    if args.trace:
        from fiber.tempo.host import trace_cpu

        torch.set_num_threads(1)
        trace_cpu(policy)
    if args.skip_braked:
        from fiber.tempo.idle import skip_braked

        torch.set_num_threads(1)
        skip_braked(policy)
    policy.reset(image("goal"))
    command = policy.act(image("start"))
    if command.shape != (1, 2) or not torch.isfinite(command).all() or command.abs().max() > 1:
        raise RuntimeError("Invalid command")
    print("Learned parameters", sum(p.numel() for p in policy.parameters()))
    print("First relative pusher command", command[0].tolist())
    print("Use act on each new RGB observation for the remaining 24 commands.")


if __name__ == "__main__":
    main()
