"""Compare control prefixes before the first late correction could be applied."""

from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from .challenge import SOURCE, digest, filename, lock
from .confirm_report import CSV, DIR, OUT, RESULT, SOURCE_NAME
from .transcript import FITS, check, check_trial, emit, inventory, read, sha

LEDGER = DIR / "prefix.csv"
SUMMARY = DIR / "prefix.json"
KEYS = ["panel", "group", "index", "fit", "shared", "no_late", "first_difference", "peak"]


def compare(a, b):
    """Compare the shared time window only. A shorter sequence is counted separately."""
    x, y = (np.asarray(d["actions"][:35], np.float32) for d in (a, b))
    n = min(len(x), len(y))
    change = np.abs(x[:n] - y[:n]).max(1)
    different = np.flatnonzero(change > 0)
    at = int(different[0] + 1) if len(different) else n + 1 if len(x) != len(y) else 0
    return at, float(change.max())


def original():
    info = read(RESULT)
    check(digest(CSV) == info["ledger"] and lock()[1] == info["lock"], "Confirmation")
    return list(csv.DictReader(io.StringIO(CSV.read_text())))


def extract(root):
    files = inventory(SOURCE_NAME)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(KEYS)
    cases = original()
    for panel, task in SOURCE.items():
        rows = [r for r in cases if r["panel"] == panel]
        for s in FITS:
            records = []
            for k in ("shared", "no_late"):
                f = filename(panel, s, k)
                path = root / f
                check(digest(path) == files[str(OUT / f)]["sha256"], "Actions")
                records.append(read(path)["records"])
            for row, a, b in zip(rows, *records, strict=True):
                hits = []
                for k, r in zip(("shared", "no_late"), (a, b), strict=True):
                    values = tuple(int(row[t]) for t in ("row", "episode", "start", f"{k}_{s}"))
                    check(check_trial(r, task) == values, "Case")
                    hits.append(r["first_hit"])
                writer.writerow([panel, row["group"], row["index"], s, *hits, *compare(a, b)])
    return stream.getvalue()


def measure(rows):
    a, b, d, peak = np.array(rows, dtype=float).T
    x = np.where((0 < a) & (a <= 35), a, 0)
    y = np.where((0 < b) & (b <= 35), b, 0)
    check(np.all((d > 0) | (x == y)) and np.all((peak > 0) == (d > 0)), "Command prefix")
    return dict(
        n=len(d),
        different=int((d > 0).sum()),
        earliest=int(d[d > 0].min()) if (d > 0).any() else 0,
        max_abs=float(peak.max()),
        over_one_percent=int((peak > 0.01).sum()),
        first35=int((x != y).sum()),
        by35=dict(gain=int(((x > 0) & (y == 0)).sum()), loss=int(((y > 0) & (x == 0)).sum())),
        by50=dict(gain=int(((a > 0) & (b == 0)).sum()), loss=int(((b > 0) & (a == 0)).sum())),
    )


def report(text):
    source = original()
    rows = csv.DictReader(io.StringIO(text))
    check(rows.fieldnames == KEYS, "Prefix fields")
    groups = defaultdict(list)
    for p in SOURCE:
        for s in FITS:
            for case in (c for c in source if c["panel"] == p):
                row = next(rows)
                check(
                    [row[k] for k in KEYS[:6]]
                    == [
                        p,
                        case["group"],
                        case["index"],
                        str(s),
                        case[f"shared_{s}"],
                        case[f"no_late_{s}"],
                    ],
                    "Case order",
                )
                v = [int(row[k]) for k in KEYS[4:7]] + [float(row["peak"])]
                check(0 <= v[2] <= 35 and 0 <= v[-1] <= 2, "Limits")
                groups[p].append(v)
                groups["all"].append(v)
                if p in ("elbow", "lifting"):
                    groups[p + "_" + row["group"]].append(v)
    check(next(rows, None) is None, "Extra row")
    stats = {k: measure(v) for k, v in groups.items()}
    data = read(RESULT)["evidence"]["matching_first_35"]
    all_rows = stats["all"]
    check(
        data
        == dict(
            checked=all_rows["n"], different=all_rows["different"], max_abs=all_rows["max_abs"]
        ),
        "Original summary",
    )
    return dict(original=digest(CSV), ledger=sha(text.encode()), statistics=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    check(a.raw or not a.write, "Require action traces")
    text = extract(a.raw) if a.raw else LEDGER.read_text()
    result = report(text)
    emit(LEDGER, text, a.write)
    emit(SUMMARY, result, a.write)
    print(result["statistics"]["all"])
    print(result["statistics"]["elbow_extreme"])
