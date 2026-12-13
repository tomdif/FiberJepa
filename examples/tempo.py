"""Turn two 224-pixel images into the first command of a 25-command trial."""

from __future__ import annotations

import torch

from examples.contour import image
from fiber.tempo.controller import TempoPolicy


def main():
    policy = TempoPolicy(seed=0)
    policy.reset(image("goal"))
    command = policy.act(image("start"))
    if command.shape != (1, 2) or not torch.isfinite(command).all() or command.abs().max() > 1:
        raise RuntimeError("Invalid command")
    print("Learned parameters", sum(p.numel() for p in policy.parameters()))
    print("First relative pusher command", command[0].tolist())
    print("Use act on each new RGB observation for the remaining 24 commands.")


if __name__ == "__main__":
    main()
