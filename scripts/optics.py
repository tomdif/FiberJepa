"""Cache deterministic visual tokens and never expose HDF5 labels."""

import argparse
import time
from pathlib import Path

import numpy as np

from fiber.data import Archive
from fiber.vision import observe


def build(task, root="data", full=False):
    with Archive(task, root) as d:
        t = time.monotonic()
        blocks = []
        for i, im in d.prefix_blocks(stop=d.episodes.n if full else None):
            blocks.append(observe("push_edge" if full and task == "pusht" else task, im))
            if i % 50000 == 0:
                print(task, i, f"{time.monotonic() - t:.1f}", flush=True)
        z = np.concatenate(blocks)
        print(task, z.shape, "fraction fully visible", np.isfinite(z).all(-1).mean())
        suffix = "full" if full else "optical"
        np.save(Path(root) / f"{task}.{suffix}.npy", z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["tworoom", "pusht", "reacher"], nargs="+")
    p.add_argument("--full", action="store_true")
    opt = p.parse_args()
    for task in opt.task:
        build(task, full=opt.full)
