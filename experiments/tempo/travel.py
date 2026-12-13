"""Post hoc breakdown by a simple approach-and-push distance.

Diagnostic only. This uses the puzzle definition after scoring and supplies
no input to a policy. In particular, the nominal contact point is not a
necessary part of a trajectory and these distances are not lower bounds.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT
from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha

from .development import BASE, DRAW, OUTPUT, inputs, pilot

DRAWS = (DRAW, 33460029)
EDGES = (0, 400, 500, 600, 650)
FIELDS = ["draw", "pair", "task", "approach", "push", "total", *[f"hit_{k}" for k in SEEDS]]


def distances(tasks):
    start = tasks[..., 0, :].astype(float)
    p = start[..., :2]
    center = start[..., 2:4]
    delta = tasks[..., 1, 2:4].astype(float) - center
    contact = center - 52 * delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1)
    approach = np.abs(contact - p).max(-1)
    push = np.abs(delta).max(-1)
    return np.stack([approach, push, approach + push], -1)


def free_distance(n=16):
    """One axis with unit input, no obstacle, no contact, and initially at rest."""
    x = v = 0.0
    for _ in range(n):
        target = x + 100
        for _ in range(10):
            v += 0.01 * (100 * (target - x) - 20 * v)
            x += 0.01 * v
    return x


def groups(distance, solved):
    require(
        distance.shape == solved.shape[:-1] and solved.shape[-1] == len(SEEDS),
        "Travel breakdown dimensions",
    )
    groups = []
    for i, k in enumerate(EDGES):
        upper = EDGES[i + 1] if i + 1 < len(EDGES) else None
        selected = (distance >= k) & (distance < (upper or np.inf))
        result = solved[selected]
        groups.append(
            dict(
                lower=k,
                upper=upper,
                distinct=len(result),
                trials=result.size,
                hits=int(result.sum()),
                none=int((~result.any(1)).sum()),
                by_fit=result.sum(0).tolist(),
            )
        )
    require(sum(r["trials"] for r in groups) == solved.size, "Incomplete bins")
    return groups


def report(root=None):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    saved = None
    if root is None:
        saved = csv.reader(io.StringIO((OUTPUT / "travel.csv").read_text()))
        require(next(saved) == FIELDS, "Travel columns")
    series = []
    solved = []
    for draw in DRAWS:
        rows = inputs(draw)
        group = np.stack([cases for _, cases in rows])
        x = distances(group)
        outcomes = np.empty((len(group), COUNT, len(SEEDS)), dtype=bool)
        for j in range(len(group)):
            if root is not None:
                for i, s in enumerate(SEEDS):
                    f = root / "tempo-dev" / pilot(draw, BASE, s) / f"trial{j:02d}.npz"
                    with np.load(f, allow_pickle=False) as a:
                        outcomes[j, :, i] = a["hold"] > 0
            for k in range(COUNT):
                if saved is not None:
                    r = next(saved)
                    require(
                        r[:3] == [str(draw), str(j), str(k)]
                        and len(r) == len(FIELDS)
                        and set(r[6:]) <= {"0", "1"},
                        "Travel record",
                    )
                    outcomes[j, k] = np.array(r[6:], dtype=int)
                writer.writerow(
                    [draw, j, k, *[f"{z:.6f}" for z in x[j, k]], *outcomes[j, k].astype(int)]
                )
        series.append(x[..., 2])
        solved.append(outcomes)
        require(
            outcomes.sum((0, 1)).tolist()
            == read(OUTPUT / "diagnostics.json")["tempo_by_seed"][str(draw)],
            "Development totals changed",
        )
    if saved is not None:
        require(next(saved, None) is None, "Extra travel rows")
    return stream.getvalue(), dict(
        free_axis_travel=round(free_distance(), 6),
        bins=groups(np.concatenate(series), np.concatenate(solved)),
    )


def audit(root=None, export=False):
    data, stats = report(root)
    output = OUTPUT / "travel.csv"
    table = OUTPUT / "travel.json"
    if export:
        require(root is not None, "Export from the recorded trials")
        with output.open("x") as f:
            f.write(data)
        with table.open("x") as f:
            f.write(json.dumps(dict(**stats, sha256=sha(output)), indent=2) + "\n")
    require(
        data == output.read_text() and read(table) == dict(**stats, sha256=sha(output)),
        "Travel audit",
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--export", action="store_true")
    print(audit(**vars(parser.parse_args())))
