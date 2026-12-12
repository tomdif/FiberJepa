"""Plan the first push from the two recorded RGB inputs on CPU."""

from __future__ import annotations

from pathlib import Path

import cv2
import torch

from fiber.contour import make_policy

EXAMPLE = Path(__file__).resolve().parents[1] / "benchmarks/contour"


def image(name):
    path = EXAMPLE / f"{name}.png"
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if pixels is None or pixels.shape != (224, 224, 3):
        raise ValueError(f"Expected a 224 × 224 RGB image at {path}")
    rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).unsqueeze(0)


def main():
    policy = make_policy(1, "cpu")
    policy.reset(image("goal"))
    action = policy.act(image("start"))
    if action.shape != (1, 2) or not torch.isfinite(action).all() or action.abs().max() > 1:
        raise RuntimeError("Invalid command")
    print("First relative pusher command", action[0].tolist())
    print("Repeat act with the next camera frame after each command.")


if __name__ == "__main__":
    main()
