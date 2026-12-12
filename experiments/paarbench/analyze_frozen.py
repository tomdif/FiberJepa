"""Regrade raw Covered commands and checkpoints, or check the compact tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from .paired import compare
from .references import KEYS, cases, verify
from .registry import HERE, check, sha

FITS = (0, 42, 3072)
PANELS = ("pushobj_shift", "pushobj")
NAMES = [*KEYS, "start", "goal", *[f"first_{k}" for k in FITS], *[f"commands_{k}" for k in FITS]]
HASH = re.compile("[0-9a-f]{64}")


def audit(row):
    commands = np.asarray(row["commands"], dtype="<f4")
    verify(commands.shape == (100, 2) and np.isfinite(commands).all(), "Action shape")
    verify(hashlib.sha256(commands.tobytes()).hexdigest() == row["action_sha256"], "Action hash")
    verify(len(row["checks"]) == 20, "Checkpoint count")
    first = 0
    for t, (success, p, b, a, d) in enumerate(row["checks"], 1):
        verify(
            np.isfinite([p, b, a, d]).all() and min(p, b, a, d) >= 0 and a <= np.pi, "Measurement"
        )
        verify(
            type(success) is bool and success == (np.hypot(p, b) < 20 and a < np.pi / 9), "Score"
        )
        if success and not first:
            first = t * 5
    verify(row["first"] == first, "First hit")
    return first


def build(directory):
    lock = check()
    records = []
    for panel in PANELS:
        cache = {}
        for label in cases(panel):
            _, shape, seed, local, *_ = label
            view = set()
            digest = []
            scores = []
            for fit in FITS:
                key = (shape, seed, fit)
                if key not in cache:
                    tag = "plus" if shape == "+" else shape
                    file = directory / f"{tag}_e{seed}_s{fit}.json"
                    if not file.exists() and shape == "+":
                        file = directory / f"+_e{seed}_s{fit}.json"
                    report = json.loads(file.read_text())
                    rows = report["rows"]
                    verify(
                        report
                        == dict(
                            revision=lock["benchmark"],
                            shape=shape,
                            cohort=seed,
                            fit=fit,
                            targets=lock["targets"][shape],
                            rows=rows,
                            replayed=True,
                        ),
                        file,
                    )
                    verify(len(rows) == 50, file)
                    cache[key] = rows
                record = cache[key][local]
                verify([int(record[k]) for k in KEYS[3:]] == list(label[3:]), "Episode mismatch")
                scores.append(audit(record))
                view.add((record["start"], record["goal"]))
                digest.append(record["action_sha256"])
            verify(len(view) == 1, "Differences in paired images")
            records.append([*label, *view.pop(), *scores, *digest])
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(NAMES)
    w.writerows(records)
    return s.getvalue()


def analyze(text):
    check()
    stream = csv.reader(io.StringIO(text))
    verify(next(stream) == NAMES, "Columns")
    result = {}
    for panel in PANELS:
        scores = []
        for key in cases(panel):
            row = next(stream)
            verify(row[: len(key)] == list(map(str, key)) and len(row) == len(NAMES), "Case order")
            verify(all(HASH.fullmatch(x) for x in row[9:11] + row[-3:]), "Hash")
            scores.append([int(k) for k in row[-6:-3]])
        result[panel] = compare(panel, np.array(scores))
    verify(next(stream, None) is None, "Unexpected rows")
    result["first_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return result


def run(traces=None, create=False):
    path = HERE / "frozen-first.csv"
    destination = HERE / "frozen-results.json"
    verify(
        not create or (traces and not path.exists() and not destination.exists()),
        "Choose new outputs",
    )
    data = build(traces) if traces is not None else path.read_text()
    report = analyze(data)
    if create:
        with path.open("x", newline="") as stream:
            stream.write(data)
        with destination.open("x") as f:
            f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    verify(sha(path) == report["first_sha256"], "First-hit table")
    verify(json.loads(destination.read_text()) == report, "Frozen summary changed")
    for panel in PANELS:
        v = report[panel]
        print(panel, v["all"]["hits"], "/", v["all"]["n"], v["paired"]["frozen"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path)
    p.add_argument("--create", action="store_true")
    a = p.parse_args()
    run(a.traces, a.create)
