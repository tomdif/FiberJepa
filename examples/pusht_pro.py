"""One CPU planning call from two synthetic RGB observations.

Get the seed-0 checkpoint first. The drawings exercise the controller interface.
Only the official grader establishes benchmark success.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fiberjepa import PushTProController


def scene(center: tuple[int, int], pusher: tuple[int, int]) -> np.ndarray:
    """Generate one axis-aligned T silhouette in a white 224-pixel square."""
    y, x = np.mgrid[:224, :224]
    dx, dy = x - center[0], y - center[1]
    bar = (abs(dx) <= 26) & (dy >= -18) & (dy < -5)
    stem = (abs(dx) <= 6) & (dy >= -5) & (dy < 35)
    disk = (x - pusher[0]) ** 2 + (y - pusher[1]) ** 2 <= 6.5**2
    image = np.full((224, 224, 3), 255, dtype=np.uint8)
    image[bar | stem] = [142, 163, 183]
    image[disk] = [78, 126, 255]
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/pro_0.pt"))
    args = parser.parse_args()
    controller = PushTProController(args.checkpoint)
    controller.reset(scene((144, 91), (82, 42)))
    action = controller.act(scene((99, 91), (57, 110)))
    print(f"First normalized simulator command {action.tolist()}")
