"""Reconcile each released shared-encoder reference with identical starting draws."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .transcript import (
    DOCS,
    EVAL,
    FITS,
    ROOT,
    TASKS,
    check,
    combined,
    emit,
    inventory,
    packet,
    read,
    sha,
)

COLUMNS = ("panel", "task", "eval_seed", "row", "episode", "start")
FIRST = DOCS / "peer.csv"
DETAIL = DOCS / "peer.json"
PUBLISHED = {
    # Counts implied by the authors' public per-fit percentage table (n=300).
    "tworoom": [256, 244, 234],
    "reacher": [289, 292, 294],
    "cube": [300, 300, 300],
    "pusht": [255, 260, 260],
}
COHORTS = {"cold": (42,), "official": EVAL}


def draws(label):
    file = "native" if label == "cold" else "official"
    path = Path("benchmarks/standard") / (file + ".csv")
    with path.open() as fd:
        return [{k: r[k] for k in COLUMNS[1:]} for r in csv.DictReader(fd)]


def table():
    return [(label, *[r[k] for k in COLUMNS[1:]]) for label in COHORTS for r in draws(label)]


def collect(root, materials):
    archive = materials["shared-peer"]
    flags = {}
    peaks = {}
    results = {}
    for task in TASKS:
        flags[task] = {}
        for seed in FITS:
            for label, group in COHORTS.items():
                for e in group:
                    f = Path("intact") / task / f"s{seed}_{label}_{e}.json"
                    meta, rows = packet(f, archive, root, bound=False)
                    mdl = meta["policy"]
                    check(
                        meta["seed"] == e
                        and meta["task"] == task
                        and meta["panel"] == label
                        and meta["history"] == (label == "official"),
                        "Panel",
                    )
                    check(
                        meta["batch"] == 10 and len(rows) == (100 if label == "official" else 50),
                        "Size",
                    )
                    check(
                        mdl["seed"] == seed and mdl["horizon"] == 5 and mdl["commit"] == 25,
                        "Policy settings",
                    )
                    check(flags[task].setdefault(str(seed), mdl) == mdl, "Model changed")
                    moves = [float(np.max(np.abs(r["actions"]))) for r in read(root / f)["records"]]
                    data = peaks.setdefault(label, {}).setdefault(task, dict(over=0, maximum=0))
                    data["over"] += sum(x > 1.000001 for x in moves)
                    data["maximum"] = max(data["maximum"], max(moves))
                    for row, episode, offset, first in rows:
                        key = (label, task, str(e), str(row), str(episode), str(offset))
                        check(seed not in results.setdefault(key, {}), "Duplicate result")
                        results[key][seed] = first
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow((*COLUMNS, *[f"fit_{s}" for s in FITS]))
    for key in table():
        item = results.pop(key)
        writer.writerow((*key, *[item[s] for s in FITS]))
    check(not results, "Unmatched input")
    return output.getvalue(), flags, peaks


def grades(text):
    reader = csv.reader(io.StringIO(text))
    check(tuple(next(reader)) == (*COLUMNS, *[f"fit_{s}" for s in FITS]), "Columns")
    stats = {}
    for key in table():
        row = next(reader)
        check(
            tuple(row[: len(COLUMNS)]) == key and len(row) == len(COLUMNS) + 3,
            "Start or policy mismatch",
        )
        stats.setdefault(key[0], {}).setdefault(key[1], []).append(
            list(map(int, row[len(COLUMNS) :]))
        )
    check(next(reader, None) is None, "Extra records")
    panels = {}
    for label, group in stats.items():
        arms = {}
        for task, entries in group.items():
            a = np.array(entries)
            check(a.shape == (len(COHORTS[label]) * (50 if label == "cold" else 100), 3), "Count")
            arms[task] = a
        overall = combined({t: a.flatten() for t, a in arms.items()})
        by_seed = {
            str(seed): combined({t: a[:, j] for t, a in arms.items()})
            for j, seed in enumerate(FITS)
        }
        panels[label] = dict(pooled=overall, by_fit=by_seed)
    return panels


def main(raw, write):
    check(not write or raw, "Rebuild from action records")
    materials = {"shared-peer": inventory("shared-peer")}
    check(len(materials["shared-peer"]) == 48, "Missing shard")
    if raw:
        compact, methods, bounds = collect(raw, materials)
    else:
        compact = FIRST.read_text()
        info = read(DETAIL)
        methods, bounds = info["policies"], info["raw_action_bounds"]
    for seed in FITS:
        arms = [methods[t][str(seed)] for t in TASKS]
        check(
            len({m["ckpt"] for m in arms}) == 4 and len({m["encoder_sha256"] for m in arms}) == 1,
            "Shared encoder",
        )
    panels = grades(compact)
    header = dict(
        policies=methods,
        csv_sha256=sha(compact.encode()),
        raw_action_bounds=bounds,
        panels=panels,
        published=PUBLISHED,
    )
    emit(FIRST, compact, write)
    emit(DETAIL, header, write)
    for name, tab in panels.items():
        print(name)
        for t, a in tab["pooled"].items():
            print(t, a["solved"], a["cases"], a["by"]["25"], round(a["capped"], 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, nargs="?", const=ROOT)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
