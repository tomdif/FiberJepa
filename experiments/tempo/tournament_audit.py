"""Verify exact practice digests and count entry proxies without the CUDA simulator."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha, write

from .choice_data import arrival
from .tournament import (
    FOLDER,
    GROUPS,
    LANES,
    REPEATS,
    TRAIN,
    scene,
    settings,
    verify,
)

MANIFEST = Path("benchmarks/artifacts/tempo-tournament.json")
RESULT = Path("benchmarks/tempo/tournament/practice.json")


def match(original, generated):
    require(original.keys() == generated.keys(), "Fields changed")
    a = np.asarray([original[k] for k in sorted(original)])
    b = np.asarray([generated[k] for k in sorted(original)])
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite sampling parameter")
    require(np.array_equal(a.astype("<f4"), b.astype("<f4")), "Changed float32 parameters")
    d = np.abs(a - b).max()
    require(d <= 1e-12, "Excess double precision drift")
    return float(d)


def count(times):
    timely = times <= 16
    start = len(times)

    def detail(a):
        total = a.sum(-1)
        return dict(
            hits=int(a.sum()),
            attempts=int(a.size),
            possible=int(a.any(-1).sum()),
            reliable=int(a.all(-1).sum()),
            histogram=np.bincount(total, minlength=a.shape[1] + 1).tolist(),
        )

    return dict(
        starts=start,
        first_four=detail(timely[:, :4]),
        last_four=detail(timely[:, 4:]),
        all_eight=detail(timely),
        counts=np.bincount(times.ravel(), minlength=23).tolist(),
    )


def run():
    torch.set_num_threads(2)
    index = read(MANIFEST)["files"]

    def verified(name):
        file = FOLDER / name
        require(sha(file) == index[str(file)]["sha256"], f"Changed {file}")
        return file

    require(len(index) == GROUPS + 2, "Practice files")
    require(read(verified("settings.json")) == settings(), "Teacher or source changed")
    rows = read(verified("practice.json"))
    require(len(rows) == GROUPS, "Sampling table")
    drifts, entries = [], []
    seen = set()
    for j, row in enumerate(rows):
        file = verified(f"set{j:04d}.npz")
        require(index[str(file)]["sha256"] == row["digest"], "Group digest")
        body, camera, tasks, seed = scene(j)
        require(
            row["index"] == j and row["rng"] == seed and row["train"] == (j < TRAIN),
            "Split or seed",
        )
        require(row["cases"] == hashlib.sha256(tasks.tobytes()).hexdigest(), f"Starts {j}")
        require(row["cases"] not in seen, "Duplicate task group")
        seen.add(row["cases"])
        drifts.append([match(row["body"], asdict(body)), match(row["camera"], asdict(camera))])
        with np.load(file, allow_pickle=False) as z:
            record = dict(z)
        verify(record)
        steps, _ = arrival(torch.from_numpy(record["code"]), torch.from_numpy(record["goal"]))
        entries.append(steps.reshape(LANES, REPEATS).numpy())
    print(
        "Groups with body/camera rounding and maximum drift",
        np.count_nonzero(drifts, axis=0),
        np.max(drifts, axis=0),
    )
    t = np.stack(entries)
    result = {}
    for split, v in (("training", t[:TRAIN]), ("validation", t[TRAIN:])):
        result[split] = {
            "all": count(v.reshape(-1, REPEATS)),
            "ordinary": count(v[:, :6].reshape(-1, REPEATS)),
            "selected": count(v[:, 6:].reshape(-1, REPEATS)),
        }
        summary = result[split]["all"]
        print(split, summary["starts"], summary["all_eight"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    record = run()
    if args.export:
        RESULT.parent.mkdir(exist_ok=True, parents=True)
        write(RESULT, record)
    require(record == read(RESULT), "Changed counts")
