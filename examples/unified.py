"""Run Fiber-JEPA Unified with two RGB images and a single weight file."""

import argparse
from pathlib import Path

import cv2
import torch

from fiber import sparse, unified

BASE = Path(__file__).resolve().parents[1]
PAIR = BASE / "benchmarks/shared/arrangements"


def image(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def demo(
    weights, device, current, goal, actuators, accelerate, interval=5, combined=False, v2=False
):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if v2 and combined:
        raise ValueError("Choose one of Unified v2 and Combined")
    if v2 or combined:
        if v2:
            from fiber import unified_v2 as api

            path = weights or BASE / "models/unified-v2/unified_v2_0.pt"
        else:
            from fiber import combined as api

            path = weights or BASE / "models/hindsight/hindsight_0.pt"
        model = api.controller(path, device, interval=interval, accelerate=accelerate)
    else:
        api = {5: unified, 10: sparse}[interval]
        path = weights or BASE / "models/shared/prior_0.pt"
        model = api.controller(path, device, accelerate=accelerate)
    episode = api.Session(model, image(goal), actuators)
    commands = episode.advance(image(current))
    print(f"{model.meta['parameters']:,} parameters | {model.meta['forecasts']} forecasts")
    print(commands)
    print(f"Call episode.advance again after executing these {interval} simulated commands.")
    return commands


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, help="Override the matching seed 0 weights")
    version = p.add_mutually_exclusive_group()
    version.add_argument(
        "--v2", action="store_true", help="Use Unified v2 with contact training and image alignment"
    )
    version.add_argument(
        "--combined", action="store_true", help="Use the version with online response calibration"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--accelerate", action="store_true")
    p.add_argument("--interval", type=int, choices=(5, 10), default=5)
    p.add_argument("--current", type=Path, default=PAIR / "first.png")
    p.add_argument("--goal", type=Path, default=PAIR / "last.png")
    p.add_argument("--actuators", type=int, default=2)
    demo(**vars(p.parse_args()))
