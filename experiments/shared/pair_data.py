"""Reconstruct training assignments and verify paired RGB transitions."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive

from .data import BLOCK, DIM, PAST, SIDE, SPAN, TASKS, check, digest, pad, signature
from .pairs import FOLDER, GROUP, GROUPS, starts, vary
from .transcript import DOCS, emit

RECEIPT = DOCS / "paired-training.json"
FRAMES = 1 + 2 * (SPAN // BLOCK)


def partial(db, pool, group):
    key = FOLDER / db.task / f"pair{group:03d}.npz"
    with np.load(key, allow_pickle=False) as f:
        check(
            set(f.files) == {"rgb", "past", "rows", "commands", "jitter"},
            "Unexpected training field",
        )
        rgb, past, rows, commands, jitter = (
            f[k] for k in ("rgb", "past", "rows", "commands", "jitter")
        )
    check(rgb.shape == (GROUP, FRAMES, SIDE, SIDE, 3) and rgb.dtype == np.uint8, "Image format")
    check(np.array_equal(rows, pool[group * GROUP : (group + 1) * GROUP]), "Wrong training source")
    check(past.dtype == np.float32 and np.array_equal(past, pad(db.histories(rows))), "Past")
    target = pad(vary(db.act[rows[:, None] + np.arange(SPAN)], group))
    check(commands.dtype == np.float32 and np.array_equal(commands, target), "Action mismatch")
    check(
        jitter.shape == (GROUP, 2)
        and jitter.min() >= 0
        and jitter[:, 0].max() <= 2
        and jitter[:, 1].max() < 0.03,
        "Reset",
    )
    return rgb, past, commands, jitter


def allocate(device, number):
    size = number * GROUP * len(TASKS)
    return (
        torch.empty((size, FRAMES, SIDE, SIDE, 3), device=device, dtype=torch.uint8),
        torch.empty((size, PAST, DIM), device=device),
        torch.empty((size, 2, SPAN, DIM), device=device),
    )


def inspect(number=GROUPS, storage=None):
    check(0 < number <= GROUPS, "Pair count")
    result = {}
    for i, task in enumerate(TASKS):
        with Archive(task) as db:
            rows = starts(task, db.episodes)
            image_hash = hashlib.sha256()
            control_hash = hashlib.sha256()
            drift, signal, noise, match = [], [], [], []
            for group in range(number):
                rgb, h, u, jitter = partial(db, rows, group)
                image_hash.update(memoryview(np.ascontiguousarray(rgb)))
                control_hash.update(memoryview(np.ascontiguousarray(u)))
                control_hash.update(memoryview(np.ascontiguousarray(h)))
                if storage is not None:
                    start = (i * number + group) * GROUP
                    for target, x in zip(storage, (rgb, h, u), strict=True):
                        target[start : start + GROUP].copy_(torch.from_numpy(x))
                err = np.abs(u[:, 0].sum(1, dtype=np.float64) - u[:, 1].sum(1, dtype=np.float64))
                drift.append(err.max())
                noise.append(jitter)
                delta = np.abs(rgb[:, 5].astype(np.int16) - rgb[:, 10])
                signal.append(delta.mean((1, 2, 3)))
                match.append((delta.max((1, 2, 3)) == 0))
            change = np.concatenate(signal)
            resets = np.concatenate(noise)
            chosen = rows[: number * GROUP]
            result[task] = dict(
                examples=len(chosen),
                sources=len(np.unique(db.episodes.ep[chosen])),
                row_sha=signature(chosen),
                rgb_sha=image_hash.hexdigest(),
                action_sha=control_hash.hexdigest(),
                maximum_sum_error=float(max(drift)),
                maximum_reset_error=int(resets[:, 0].max()),
                maximum_mean_reset_error=float(resets[:, 1].max()),
                matched_ends=int(np.concatenate(match).sum()),
                mean_rgb_difference=float(change.mean()),
                median_rgb_difference=float(np.median(change)),
            )
            print("Verified pairs", task, result[task]["examples"], flush=True)
    registry = {
        f: digest(f)
        for f in (
            "experiments/shared/pairs.py",
            "experiments/shared/pair_data.py",
            "experiments/shared/partition.py",
            "fiber/shared/planner.py",
        )
    }
    return dict(groups=number, pairs_per_task=number * GROUP, source=registry, tasks=result)


class Routes:
    def __init__(self, device, small=False, receipt=RECEIPT):
        self.device = device
        groups = 1 if small else GROUPS
        self.count = groups * GROUP
        buf = allocate(device, groups)
        self.records = inspect(groups, buf)
        if not small:
            emit(receipt, self.records)
        self.rgb, self.hist, self.commands = buf

    def sample(self, n):
        check(n % len(TASKS) == 0, "Even task mix")
        i = torch.arange(len(TASKS), device=self.device)[:, None] * self.count
        index = torch.randint(self.count, (len(TASKS), n // len(TASKS)), device=self.device)
        rows = (i + index).flatten()[torch.randperm(n, device=self.device)]
        return self.rgb[rows], self.commands[rows], self.hist[rows]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--receipt", type=Path, default=RECEIPT)
    torch.set_num_threads(1)
    args = cli.parse_args()
    emit(args.receipt, inspect(), args.write)
