"""Resample original RGB inputs into uint8 arrays without any annotation channel."""

import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

from fiber.data import DEFAULT_PREFIX, Archive


def small_rgb(x, size=112):
    if x.shape[-3:-1] == (size, size):
        return x.copy()
    return np.stack([cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in x])


def run(task, limit, size):
    start = time.monotonic()
    p = Path(f"data/{task}.rgb{size}_{limit}.npy")
    p2 = p.with_suffix(".tmp")
    with Archive(task, prefix=limit) as d:
        rgb = np.lib.format.open_memmap(p2, "w+", np.uint8, shape=(limit, size, size, 3))
        for i, im in d.prefix_blocks(stop=limit):
            rgb[i : i + len(im)] = small_rgb(im, size)
            if i % 20000 == 0:
                print(i, "elapsed", time.monotonic() - start, flush=True)
        rgb.flush()
    del rgb
    p2.replace(p)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("task", choices=DEFAULT_PREFIX)
    a.add_argument("--limit", type=int)
    a.add_argument("--size", type=int, default=112)
    o = a.parse_args()
    run(o.task, o.limit or DEFAULT_PREFIX[o.task], o.size)
