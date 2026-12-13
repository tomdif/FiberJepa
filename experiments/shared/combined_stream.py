"""Compare command outputs with and without CUDA graphs on practice images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import combined, secants

from .combined_push import HOME
from .transcript import DOCS, check, emit, sha

WEIGHT = Path("models/hindsight/hindsight_0.pt")


def frames():
    def image(key):
        path = DOCS / "arrangements" / f"{key}.png"
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        check(rgb.dtype == np.uint8 and rgb.shape == (224, 224, 3), "Practice RGB")
        return rgb

    return image("first"), image("last")


def check_case(file, interval, choice, calls, device="cuda"):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    x, y = frames()
    eager, fast = [
        combined._assemble(file, device, interval, choice, accelerate=acc) for acc in (False, True)
    ]
    left, right = [combined.Session(z, y, 2) for z in (eager, fast)]
    first, replay = [], []
    for i in range(calls):
        # Exercise sparse observations, retries and changed values in reused stages.
        rgb = np.roll(x, (3 * i % 19, 7 * i % 17), axis=(0, 1))
        a, b = left.advance(rgb), right.advance(rgb)
        first.append(a)
        replay.append(b)
        print(
            interval,
            choice,
            "after",
            i * interval,
            "maximum absolute error",
            float(np.max(np.abs(a - b))),
            flush=True,
        )
    a, b = np.stack(first), np.stack(replay)
    graph = fast.policy if interval == 5 else fast.policy.actor
    return dict(
        file=str(file),
        weights=sha(file.read_bytes()),
        interval=interval,
        search=choice,
        calls=calls,
        input_hashes=[sha(z.tobytes()) for z in (x, y)],
        eager=sha(a.tobytes()),
        accelerated=sha(b.tobytes()),
        maximum=float(np.max(np.abs(a - b))),
        different=int(np.count_nonzero(a != b)),
        phases=sorted(graph.graphs),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )


def run(steps, choice, calls, write):
    out = [check_case(WEIGHT, step, choice, calls or 210 // step) for step in steps]
    if write:
        check(not calls and set(steps) == {5, 10}, "Need full stream")
        emit(HOME / "acceleration.json", out, True)
    check(all(r["maximum"] <= 1e-5 for r in out), "Commands changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("choice", choices=list(secants.TRIALS))
    p.add_argument("--steps", type=int, choices=(5, 10), nargs="+", default=[5, 10])
    p.add_argument("--calls", type=int)
    p.add_argument("--write", action="store_true")
    run(**vars(p.parse_args()))
