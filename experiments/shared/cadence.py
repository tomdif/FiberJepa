"""Verify feedback-only comparisons of INTACT E5 on the public starts."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .published import COHORTS, COLUMNS, FIRST, grades, table
from .transcript import (
    DOCS,
    FITS,
    ROOT,
    TASKS,
    check,
    emit,
    inventory,
    packet,
    read,
    sha,
)

COMPACT = DOCS / "feedback.csv"
RECORD = DOCS / "feedback.json"


def logs(root, archive):
    expected = read(DOCS / "peer.json")["policies"]
    original = inventory("shared-peer")
    results = {}
    bounds = {}
    err = []
    for task in TASKS:
        for seed in FITS:
            for label, group in COHORTS.items():
                for e in group:
                    suffix = Path(task) / f"s{seed}_{label}_{e}.json"
                    a, b = Path("intact") / suffix, Path("feedback") / suffix
                    pre, before = packet(a, original, root, bound=False)
                    post, rows = packet(b, archive, root, bound=False)
                    policy = expected[task][str(seed)]
                    check(pre["policy"] == policy, "E5")
                    fast = {**policy, "commit": 5, "horizons": [5, 4, 3, 2, 1] * 2}
                    check(post == {**pre, "policy": fast}, "Difference beyond feedback schedule")
                    check(
                        [r[:3] for r in rows] == [r[:3] for r in before], "Different public draws"
                    )
                    peak = bounds.setdefault(label, {}).setdefault(task, dict(over=0, maximum=0))
                    for x, y in zip(
                        read(root / a)["records"], read(root / b)["records"], strict=True
                    ):
                        u, v = np.asarray(x["actions"]), np.asarray(y["actions"])
                        check(u[:5].shape == v[:5].shape, "Different first five lengths")
                        err.append(float(np.max(np.abs(u[:5] - v[:5]))))
                        high = float(np.max(np.abs(v)))
                        peak["over"] += int(high > 1.000001)
                        peak["maximum"] = max(peak["maximum"], high)
                    for row, episode, step, first in rows:
                        key = (label, task, str(e), str(row), str(episode), str(step))
                        check(seed not in results.setdefault(key, {}), "Duplicate result")
                        results[key][seed] = first
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow((*COLUMNS, *[f"fit_{s}" for s in FITS]))
    for key in table():
        values = results.pop(key)
        writer.writerow((*key, *[values[s] for s in FITS]))
    check(not results and len(err) == 4200, "Trial count")
    return (
        out.getvalue(),
        bounds,
        dict(tested=len(err), different=int(np.count_nonzero(err)), max_abs=max(err)),
    )


def changed(data):
    out = {}
    for past, new in zip(
        csv.DictReader(FIRST.open()), csv.DictReader(io.StringIO(data)), strict=True
    ):
        group = out.setdefault(past["panel"], {})
        check(all(past[k] == new[k] for k in COLUMNS), "Case order")
        for task in (past["task"], "all"):
            record = group.setdefault(
                task, {str(k): dict(gained=0, lost=0) for k in (5, 10, 15, 20, 25, 50)}
            )
            for seed in FITS:
                a, b = (int(r[f"fit_{seed}"]) for r in (past, new))
                for t, d in record.items():
                    x, y = 0 < a <= int(t), 0 < b <= int(t)
                    d["gained"] += int(y and not x)
                    d["lost"] += int(x and not y)
    return out


def main(raw, write):
    check(not write or raw, "Build from raw records")
    archive = inventory("shared-feedback")
    check(len(archive) == 48, "Incomplete comparison")
    if raw:
        data, bounds, prefix = logs(raw, archive)
    else:
        data = COMPACT.read_text()
        info = read(RECORD)
        bounds, prefix = info["raw_action_bounds"], info["initial_commands"]
    panels = grades(data)
    changes = changed(data)
    check(prefix["tested"] == 4200 and prefix["max_abs"] < 1e-5, "Different first decision")
    check(
        all(sum(task["5"].values()) == 0 for side in changes.values() for task in side.values()),
        "First hits",
    )
    info = dict(
        initial_commands=prefix,
        raw_action_bounds=bounds,
        csv_sha256=sha(data.encode()),
        reference_sha256=sha(FIRST.read_bytes()),
        panels=panels,
        changes=changes,
    )
    emit(COMPACT, data, write)
    emit(RECORD, info, write)
    print(prefix)
    for label, group in panels.items():
        print(label)
        for task, stats in group["pooled"].items():
            print(
                task, stats["by"]["25"], stats["solved"], stats["cases"], changes[label][task]["50"]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, nargs="?", const=ROOT)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
