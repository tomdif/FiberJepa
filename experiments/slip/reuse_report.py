"""Grade carry-over development trials, keeping both directions in one group."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import intervals
from experiments.transfer.records import read, require, sha

from .model import MEMORY
from .pilot_report import COLS, comparison, decode, inspect
from .reuse_pilot import (
    COUNT,
    FOLDER,
    GROUPS,
    LEVELS,
    LEVELS_USED,
    OPTIONS,
    STEPS,
    counter,
    pilot,
    sample,
)
from .surface import load

OUT = Path("benchmarks/slip/calibration")
LEDGER = Path("benchmarks/artifacts/slip-calibration.json")
GRID = tuple(LEVELS[k] for k in LEVELS_USED)
CONTRASTS = (
    *((a, "reset") for a in OPTIONS[1:]),
    *((a, a + "_wrong") for a in OPTIONS[1::2]),
    *((a, "carry") for a in OPTIONS[3::2]),
    *((a, "carry_wrong") for a in OPTIONS[4::2]),
)


def memory_audit(d, arm):
    require(d["prior"].shape == (COUNT, MEMORY + 1) and np.isfinite(d["prior"]).all(), "Memory")
    trace = d["history"]
    require(trace.shape == (COUNT, STEPS, 3) and np.isfinite(trace).all(), "Trust trace")
    w, score, seen = trace.transpose(2, 0, 1)
    require((seen[:, 0] == 0).all() and (np.diff(seen, axis=-1) >= 0).all(), "New observations")
    cap = 3.0 / np.maximum(3.0, d["prior"][:, -1:])
    if arm == "reset":
        target = np.zeros_like(w)
    elif arm == "carry":
        target = np.ones_like(w)
    elif arm == "guard":
        require(((score >= -7) & (score <= 3)).all() and (score[:, 0] == 2).all(), "Score bounds")
        target = cap * np.exp(-0.16 * seen) / (1.0 + np.exp(-score))
    elif arm == "fade":
        target = cap * np.exp(-0.90 * seen)
    else:
        raise ValueError(arm)
    require(np.allclose(w, target, rtol=1e-5, atol=1e-6), "Memory discount")


def identical(cache, key, item):
    if key not in cache:
        cache[key] = item.copy()
    require(np.array_equal(item, cache[key]), "Information changed before contact")


def collect(folder):
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(COLS)
    specs, tasks = sample()
    files = read(LEDGER)["files"]
    used = set()
    for j, (spec, cases) in enumerate(zip(specs, tasks, strict=True)):
        fixed = pilot(LEVELS_USED[0], j)
        cache = {}
        for arm in OPTIONS:
            for i in LEVELS_USED:
                mu = LEVELS[i]
                p = Path(arm) / f"level{i}/pair{j:03d}.npz"
                key = str(FOLDER / p)
                used.add(key)
                require(sha(folder / p) == files[key]["sha256"], "Trace checksum")
                d = load(folder / p)
                first, last = inspect(d, mu, spec, cases, fixed, None)
                style = arm.removesuffix("_wrong")
                memory_audit(d, style)
                source = counter(i) if arm.endswith("_wrong") else i
                identical(cache, ("donor", source), d["prior"])
                identical(cache, (style, source if style != "reset" else None), d["actions"][:, 0])
                if arm == "reset":
                    old = pilot(i, j)
                    for field in ("observation", "actions", "pose", "first", "hold"):
                        require(np.array_equal(d[field], old[field]), "Reset differs from old run")
                for k in range(COUNT):
                    w.writerow([j, k, 0, arm, mu, first[k], last[k]])
    require(set(files) == used, "Unexpected trace")
    return stream.getvalue()


def analyze(text):
    data = decode(text, GROUPS, OPTIONS, GRID, (0,))
    half = GROUPS // 2
    linked = {k: np.stack((a[:half], a[half:]), 1) for k, a in data.items()}
    out = {}
    for k, a in linked.items():
        out[k] = dict(
            solved=int(a.sum()),
            n=int(a.size),
            by_grip=a.sum((0, 1, 2, 4)).tolist(),
            by_group=a.sum((1, 2, 3, 4)).tolist(),
        )
    contrasts = {}
    values = []
    for k, z in CONTRASTS:
        row, groups = comparison(linked[k], linked[z])
        contrasts[k + "__" + z] = row
        values.append(groups * 100.0)
    ci = intervals(np.stack(values, 1), [0.95] * len(values), 20000, 155398)
    for row, interval in zip(contrasts.values(), ci, strict=True):
        row["interval95_pp"] = interval
    return dict(
        n=sum(a.size for a in data.values()),
        groups=half,
        levels=list(GRID),
        scores=out,
        contrasts=contrasts,
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--traces", type=Path)
    a.add_argument("--write", action="store_true")
    args = a.parse_args()
    table = OUT / "attempts.csv"
    scores = OUT / "summary.json"
    text = collect(args.traces) if args.traces else table.read_text()
    out = analyze(text)
    if args.write:
        require(args.traces is not None, "Expected raw development traces")
        OUT.mkdir(exist_ok=True, parents=True)
        table.write_text(text)
        scores.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    require(table.read_text() == text and read(scores) == out, "Different carry-over analysis")
    for name, v in out["scores"].items():
        print(name, v["solved"], v["n"], v["by_grip"])


if __name__ == "__main__":
    main()
