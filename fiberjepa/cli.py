"""Command line for the CPU demo and local model inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="fiber-jepa", description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    demo = commands.add_parser("demo", help="fit a response and construct two paths on CPU")
    demo.add_argument("--seed", type=int, default=17)
    plan = commands.add_parser("plan", help="choose the first command for two Push-T Pro images")
    plan.add_argument("--checkpoint", required=True, type=Path)
    plan.add_argument("--goal", required=True, type=Path)
    plan.add_argument("--current", required=True, type=Path)
    plan.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    from . import describe, forecast, steer, trajectory

    predict = commands.add_parser(
        "predict", help="predict from local images, WAV, text and readings in JSON"
    )
    forecast.arguments(predict)

    caption = commands.add_parser("describe", help="rank sentences for an image, speech or both")
    describe.arguments(caption)
    motion = commands.add_parser("steer", help="retime a predicted TwoRoom route in simulation")
    steer.arguments(motion)
    path = commands.add_parser(
        "trajectory", help="compare one to eight actions from a shared observation"
    )
    trajectory.arguments(path)
    args = parser.parse_args()
    if args.task == "demo":
        from .demo import experiment

        result = experiment(args.seed)
    elif args.task in ("describe", "predict", "steer", "trajectory"):
        try:
            result = {
                "describe": describe,
                "predict": forecast,
                "steer": steer,
                "trajectory": trajectory,
            }[args.task].run(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        import numpy as np

        try:
            from PIL import Image
        except ImportError:
            parser.error("Image input needs Pillow. Install the images extra.")
        from .inference import PushTProController

        def read(path: Path) -> np.ndarray:
            with Image.open(path) as image:
                return np.array(image.convert("RGB"))

        agent = PushTProController(args.checkpoint, device=args.device)
        agent.reset(read(args.goal))
        result = {"action": agent.act(read(args.current)).tolist()}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
