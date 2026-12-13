"""Recompute two time windows from the registered settings in a fresh process.

Compare every array, without displaying success counts or resaving a trial.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, Body, Camera
from experiments.transfer.records import read, require, sha, write

from . import corner_panel, corner_trial, extension_panel
from .pacing import STEPS, episode, verify

FILES = Path("benchmarks/tempo/recheck.json")
WINDOWS = (
    ("corner", "renew", 3072, 3, 32),
    ("extension", "strict", 42, 105, 127),
    ("extension", "recovery", 42, 0, 32),
)


def record(d):
    digest = hashlib.sha256()
    for k, v in sorted(d.items()):
        v = np.asarray(v)
        require(not v.dtype.hasobject and np.isfinite(v).all(), k)
        digest.update(f"{k}:{v.shape}:{v.dtype}".encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def run(replay):
    if replay:
        from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    values = {"corner": corner_panel.verify(True), "extension": extension_panel.check(True)}
    receipts = {}
    for panel, tag, fit, lo, hi in WINDOWS:
        spec, tasks = values[panel]
        corner = panel == "corner"
        count = corner_trial.END if corner else STEPS
        if replay:
            model = (corner_trial.policy_factory if corner else extension_panel.controller)(
                tag, fit
            )
        for j in range(lo, hi + 1):
            if corner:
                path = corner_panel.TRACES / f"{tag}_s{fit}" / f"trial{j:02d}.npz"
            else:
                path = extension_panel.TRACES / extension_panel.relative(tag, fit, j)
            with np.load(path, allow_pickle=False) as z:
                saved = dict(z)
            entry = dict(file=sha(path), records=record(saved))
            require(saved["actions"].shape == (COUNT, count, 2), "Length")
            if replay:
                scene = spec[j]
                body = Body(**scene["body"])
                sim = Simulator(body, COUNT, "cuda")
                eye = Renderer(body, Camera(**scene["camera"]), "cuda")
                fresh = episode(model, sim, eye, tasks[j], scene["rng"], steps=count)
                verify(sim, tasks[j], fresh)
                require(saved.keys() == fresh.keys(), str(path))
                for k in fresh:
                    require(np.array_equal(saved[k], fresh[k]), f"{path} {k}")
                require(record(fresh) == entry["records"], "Array bytes")
            receipts[str(path)] = entry
            if j % 10 == 0 or j == hi:
                print(panel, tag, j, "equal" if replay else "hashed", flush=True)
    return receipts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.export:
        require(args.replay and not args.export.exists(), "Write only after a fresh replay")
    records = run(args.replay)
    if args.export:
        write(args.export, records)
    require(records == read(args.export or FILES), "Different records")
    print("Verified", len(records), len(records) * COUNT, "episodes")
