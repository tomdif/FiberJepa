"""Run the published shared policy on the first push-and-return practice task."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

from fiber.shared.policy import Session, controller

ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / "benchmarks/shared/arrangements"
WEIGHTS = ROOT / "models/shared/tracker_shared_full_0_local.pt"


def image(file):
    rgb = cv2.imread(str(file))
    if rgb is None:
        raise ValueError(f"Cannot read {file}")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def demo(weights, device, current, goal, actuators):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    agent = controller(weights, device)
    stream = Session(agent, image(goal), actuators)
    commands = stream.advance(image(current))
    print(f"{agent.meta['parameters']:,} parameters | {agent.meta['forecasts']} candidate paths")
    print(commands)
    print("Supply the next observed RGB frame after these five simulated commands.")
    return commands


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--current", type=Path, default=PAIR / "first.png")
    p.add_argument("--goal", type=Path, default=PAIR / "last.png")
    p.add_argument("--actuators", type=int, default=2)
    demo(**vars(p.parse_args()))
