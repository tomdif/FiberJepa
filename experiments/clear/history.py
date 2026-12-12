"""Recompute all recorded initial history digests from the four original HDF5 files."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require

TASKS = ("pusht", "cube", "reacher", "tworoom")
LEVELS = ("strict", "moderate")
SEEDS = (0, 42, 3072)
EVAL = (0, 1, 42)


def run_path(task, level, s, ev):
    return Path(f"results/clear/manifest/{task}/base_{level}_s{s}_e{ev}.json")


def manifest_path(task, level, ev):
    return Path(f"manifests/v0.9/{task}/{level}-seed{ev}-n100.json")


def windows(actions, pairs):
    a = np.zeros((len(pairs), 5, actions.shape[-1]), dtype="<f4")
    for j, item in enumerate(pairs):
        start = int(item["start_row"])
        length = min(int(item["start_step"]), 5)
        require(0 <= length <= start <= len(actions), "History window")
        if length > 0:
            a[j, 5 - length :] = actions[start - length : start]
    require(np.isfinite(a).all(), "Invalid history")
    return a


def main(root, source):
    import h5py

    from fiber.data import FILE_NAMES

    count = 0
    for task in TASKS:
        with h5py.File(root / "data" / FILE_NAMES[task], "r") as file:
            actions = np.asarray(file["action"], dtype="<f4")
            offsets = np.cumsum(np.r_[0, np.asarray(file["ep_len"]).reshape(-1)], dtype=int)
            for level, ev in itertools.product(LEVELS, EVAL):
                m = read(source / manifest_path(task, level, ev))
                for item in m["pairs"]:
                    require(
                        offsets[item["episode_id"]] + item["start_step"] == item["start_row"],
                        "Initial offset",
                    )
                    require(
                        offsets[item["episode_id"]] + item["goal_step"] == item["goal_row"],
                        "Final offset",
                    )
                history = windows(actions, m["pairs"])
                digest = hashlib.sha256(history.tobytes()).hexdigest()
                for s in SEEDS:
                    record = read(root / run_path(task, level, s, ev))
                    require(digest == record["history_digests"][0], "Initial history mismatch")
                    count += len(history)
            print(task, "verified initial inputs across six manifests and three fits", flush=True)
    require(count == 7200, "Missing inputs")
    print("Verified", count, "initial action windows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("research/CLEAR-LeWM"))
    args = p.parse_args()
    main(args.root, args.source)
