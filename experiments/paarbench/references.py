"""Reduce the upstream public JSONL traces to paired first-hit records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from .registry import HERE, check

PANELS = {
    "pushobj_shift": ("I", "small_tee", "square"),
    "pushobj": ("T", "L", "Z", "+"),
    "pusht": ("T", "L", "Z"),
}
COHORTS = (100, 200, 300)
BATCHED = ("frozen", "static_lora", "hyperlora", "lev")
SEPARATE = ("frozen_isolated", "pad", "adajepa", "adajepa_v2")
METHODS = BATCHED + SEPARATE
ROOT = Path("research/PAARBench")
KEYS = (
    "setting",
    "shape",
    "cohort",
    "local",
    "index",
    "episode",
    "offset",
    "shared_episode",
    "shared_segment",
)
REF = HERE / "upstream.csv"


def verify(test, why):
    if not test:
        raise ValueError(why)


def cases(panel):
    manifest = json.loads((HERE / "segments.json").read_text())
    return [
        (panel, shape, seed, *[int(row[key]) for key in KEYS[3:]])
        for shape in PANELS[panel]
        for seed in COHORTS
        for row in manifest[shape]["cases"][str(seed)]
    ]


def trace(path, count):
    records = [[] for _ in range(count)]
    for line in path.read_text().splitlines():
        row = json.loads(line)
        local = row["episode_local"]
        verify(0 <= local < count, path)
        values = records[local]
        verify(row["replan"] == len(values), path)
        verify(type(row["success"]) is bool, path)
        values.append(row["success"])
        verify(any(values) == row["cumulative_success"], path)
    first = []
    for row in records:
        verify(1 <= len(row) <= 20 and (len(row) == 20 or any(row)), path)
        first.append(5 * (row.index(True) + 1) if any(row) else 0)
    return first


def upstream(panel, root, method, outputs=None):
    cfg = json.loads((root / "results" / method / (panel + ".json")).read_text())
    verify(cfg["setting"] == panel and cfg["complete"] and cfg["n"] == len(cases(panel)), panel)
    isolated = cfg["episode_isolated"]
    verify(isolated == (method in SEPARATE), method)
    times = []
    for shape in PANELS[panel]:
        for seed in COHORTS:
            test = f"test{seed}"
            rec = cfg["test_cohorts"][test]
            verify(rec["complete"] and rec["seed"] == seed and rec["n_evals"] == 50, test)
            base = (
                (outputs or root / "eval_outputs")
                / method
                / panel
                / test
                / ("plus" if shape == "+" else shape)
            )
            if isolated:
                current = [trace(base / f"ep{i:03}" / "episodes.jsonl", 1)[0] for i in range(50)]
            else:
                current = trace(base / "episodes.jsonl", 50)
            verify(
                abs(np.mean(np.array(current) > 0) - rec["success_by_shape"][shape]) < 1e-9, base
            )
            times.extend(current)
    data = np.asarray(times, dtype=int)
    verify(abs(np.mean(data > 0) - cfg["success"]) < 1e-9, method)
    return data


def export(root):
    rev = check()["benchmark"]
    actual = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    verify(rev == actual, "Wrong upstream revision")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "results", "eval_outputs"],
        check=True,
    )
    buffer = io.StringIO()
    out = csv.writer(buffer, lineterminator="\n")
    out.writerow([*KEYS, *METHODS])
    for panel in PANELS:
        labels = cases(panel)
        values = np.stack([upstream(panel, root, k) for k in METHODS], -1)
        for label, counts in zip(labels, values, strict=True):
            out.writerow([*label, *counts])
        print(panel, dict(zip(METHODS, map(int, (values > 0).sum(0)))), flush=True)
    return buffer.getvalue()


def baseline(panel):
    tags = cases(panel)
    with REF.open() as f:
        reader = csv.DictReader(f)
        verify(reader.fieldnames == [*KEYS, *METHODS], "Unexpected upstream columns")
        rows = [r for r in reader if r["setting"] == panel]
    for key, row in zip(tags, rows, strict=True):
        verify([str(v) for v in key] == [row[k] for k in KEYS], "Reordered episode")
    data = {m: np.array([int(r[m]) for r in rows]) for m in METHODS}
    for values in data.values():
        verify(np.isin(values, np.arange(0, 101, 5)).all(), "Invalid first-hit time")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    text = export(args.root)
    if args.create:
        with REF.open("x", newline="") as f:
            f.write(text)
    verify(text == REF.read_text(), "Reference table changed")
    print("Reference SHA-256", hashlib.sha256(text.encode()).hexdigest())
