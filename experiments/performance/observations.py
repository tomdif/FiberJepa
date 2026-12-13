"""Construct camera streams for local timing. No dataset images are redistributed."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from experiments.shared.transcript import TASKS, check, read

CACHE = Path("scratch/share-speed")
REFERENCE = Path("benchmarks/latency")
N = 50
OFFSET = 25
STEPS = 5
TIMES = np.arange(0, OFFSET + STEPS, STEPS)


def validate(task, arrays):
    row = arrays["row"]
    frames = arrays["frames"]
    past = arrays["history"]
    target = read(REFERENCE / (task + ".json"))
    check(np.array_equal(row, [x["row"] for x in target["records"]]), "Reference starts")
    check(
        row.shape == (N,)
        and frames.shape == (N, len(TIMES), 224, 224, 3)
        and frames.dtype == np.uint8,
        "RGB",
    )
    width = 5 if task == "cube" else 2
    check(
        past.shape == (N, 5, 5, width) and past.dtype == np.float32 and np.isfinite(past).all(),
        "History",
    )
    check(not past[:, 0].any(), "First commands")
    return hashlib.sha256(
        row.astype("<i8").tobytes() + frames.tobytes() + past.astype("<f4").tobytes()
    ).hexdigest()


def export(task, dest=CACHE):
    from fiber.data import Archive

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (task + ".npz")
    with Archive(task) as db:
        row = db.episodes.public(N, 42, OFFSET)
        ids = row[:, None] + TIMES
        check(np.all(db.episodes.ep[ids] == db.episodes.ep[row, None]), "Episode boundary")
        frames = db.frames(ids.ravel()).reshape(N, len(TIMES), 224, 224, 3)
        past = db.histories(ids[:, :-1].ravel()).reshape(N, 5, 5, -1)
        past[:, 0] = 0.0
    arrays = dict(row=row, frames=frames, history=past)
    digest = validate(task, arrays)
    if path.exists():
        check(load(task, dest)[1] == digest, "Stale cache")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    print(task, len(row), digest, flush=True)


def load(task, source=CACHE):
    with np.load(source / (task + ".npz"), allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    return a, validate(task, a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=CACHE)
    args = p.parse_args()
    for name in TASKS:
        export(name, args.dest)
