"""Exploratory failure counts after the registered analysis. No policy calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import CELLS, GROUPS, check
from .design import ANGLE, METHODS, POSITION, SEEDS, attainment
from .records import BASE, RAW, key, load_cases, pose_errors, require


def count(distance, angle, brake):
    """A brake is based on the state just before a command. Initial states are outside."""
    entry, hold = attainment(distance, angle)
    inside = (distance <= POSITION) & (angle <= ANGLE)
    before = np.zeros_like(inside)
    before[:, 1:] = inside[:, :-1]
    ticks = np.arange(1, distance.shape[1] + 1)
    late = entry > 16
    lost = (entry > 0) & (entry <= 16) & (hold < 0)
    fail = hold < 0
    # Stop counting overrides once the first successful hold completes.
    outside = (brake & ~before & (fail[:, None] | (ticks <= hold[:, None]))).any(axis=1)
    require((~(late & ~fail)).all(), "Invalid early hold")
    return dict(
        total=len(entry),
        never=int((entry < 0).sum()),
        late=int(late.sum()),
        left=int(lost.sum()),
        held=int((~fail).sum()),
        braked_outside=int(outside.sum()),
        failed_and_braked_outside=int((outside & fail).sum()),
        never_near=int((distance.min(axis=1) > POSITION).sum()),
        never_aligned=int((angle.min(axis=1) > ANGLE).sum()),
    )


def compute(root):
    summary = check(root=root)
    cases = load_cases()
    out = {}
    for name, indices in GROUPS.items():
        out[name] = {}
        for method in METHODS:
            pieces = []
            for i in indices:
                shape, view = CELLS[i]
                for seed in SEEDS:
                    file = root / key(seed, method, shape, view) / "trajectory.npz"
                    with np.load(file, allow_pickle=False) as data:
                        pieces.append(
                            count(*pose_errors(cases, shape, data["pose"]), data["brake"])
                        )
            row = {k: sum(chunk[k] for chunk in pieces) for k in pieces[0]}
            agg = summary["panels"][name]["arms"][method]
            require(row["total"] == agg["n"] and row["held"] == agg["solved"], name)
            require(row["late"] == agg["entered"] - agg["within_16"], name)
            require(row["never"] + row["late"] + row["left"] + row["held"] == row["total"], name)
            out[name][method] = row
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, help="Save counts to a new file")
    args = parser.parse_args()
    report = compute(args.traces)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(text)
    else:
        require(text == (BASE / "diagnostics.json").read_text(), "Failure counts differ")
    print("Joint shifts", report["joint"]["fiber"])
