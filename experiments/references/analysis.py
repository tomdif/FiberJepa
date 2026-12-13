"""Shared checks for local reruns of the upstream solver.

Intervals resample the task *source* while averaging over all repeats. They
describe variation over the published panels, conditional on the policies.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from experiments.droid.analyze import check, sha

from .common import load, validate_solve

BOOTSTRAP = 149843
DRAWS = 50000
INVENTORY = Path("benchmarks/artifacts")


def archive(root, name, relative):
    p = root / relative
    item = load(INVENTORY / (name + ".json"))["files"][str(Path("results") / relative)]
    check(item["sha256"] == sha(p) and item["bytes"] == p.stat().st_size, str(relative))
    return p


def paired(diff, source, *, seed=BOOTSTRAP, draws=DRAWS):
    """Percentile interval for a case mean using whole source clusters.

    The number of *cases* in the resample can vary. A case always gets unit
    weight, including in a cluster that contributed several starting points.
    """
    diff = np.asarray(diff, dtype=float)
    check(diff.shape == (len(source),) and diff.size > 0 and np.isfinite(diff).all(), "Panel")
    groups, index = np.unique(source, return_inverse=True)
    n = len(groups)
    size = np.bincount(index)
    sums = np.bincount(index, weights=diff)
    gen = np.random.Generator(np.random.PCG64(seed))
    pieces = []
    for start in range(0, draws, 2500):
        idx = gen.integers(0, n, size=(min(draws - start, 2500), n))
        pieces.append(sums[idx].sum(1) / size[idx].sum(1))
    bounds = np.quantile(np.concatenate(pieces), [0.025, 0.975])
    return dict(
        cases=len(diff),
        sources=n,
        delta=float(diff.mean()),
        interval95=bounds.tolist(),
        higher=int((diff > 0).sum()),
        lower=int((diff < 0).sum()),
        equal=int((diff == 0).sum()),
    )


def cost_report(solves):
    for sequence in solves:
        validate_solve(sequence)
    costs = [line for rows in solves for line in rows]
    keys = sorted({line["level"] for line in costs})
    per_level = {}
    for level in keys:
        rows = [row for row in costs if row["level"] == level]
        per_level[str(level)] = dict(
            calls=len(rows),
            recorded_seconds=sum(r["wall_clock"] for r in rows),
            horizons=sorted({r["horizon"] for r in rows}),
            samples_per_call=sorted({r["num_samples"] for r in rows}),
            iterations=sum(r["n_iters"][0] for r in rows),
            samples_times_iterations=sum(r["num_samples"] * r["n_iters"][0] for r in rows),
        )
    return dict(cases=len(solves), by_level=per_level)


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def compact(folder):
    return load(folder / "reference-runs.json")


def save_or_compare(folder, output, entries):
    import json

    for key, content in entries.items():
        data = (
            json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n"
            if key.endswith(".json")
            else content
        )
        if output is None:
            check((folder / key).read_text() == data, f"Mismatch {key}")
        else:
            output.mkdir(exist_ok=True, parents=True)
            with (output / key).open("x") as f:
                f.write(data)
