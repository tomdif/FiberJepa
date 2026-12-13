"""Recompute the selected response estimator from all 18,432 practice attempts."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fiber.response import TRIALS

from .actuation import FOLDER, PRACTICE, effective
from .placement_report import rank
from .response import OUT, config
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_lock import lock
from .transfer_report import describe, hits, pair
from .turn_return import read_cases
from .turn_test import commands

LEDGER = FOLDER / "practice.csv"
SUMMARY = FOLDER / "practice.json"
TOTAL = 18432
COLUMNS = ("condition", "method", "fit", "case", "kind", "hit")


def metadata(data, s, k, device="cpu"):
    d = dict(data["policies"][str(s)]["unified"], device=device)
    if TRIALS[k] is not None:
        d["response"] = asdict(TRIALS[k])
    return d


def extract(raw):
    manifest = inventory("unified-response")
    used = set()
    frozen, _ = lock()
    scenes, sig = read_cases("practice")
    output = io.StringIO()
    w = csv.writer(output, lineterminator="\n")
    w.writerow(COLUMNS)
    for mode in PRACTICE:
        for k in TRIALS:
            for s in FITS:
                path = raw / mode / str(s) / (k + ".json")
                proof = path.with_suffix(".verified.json")
                for f in (path, proof):
                    name = str(OUT / f.relative_to(raw))
                    check(
                        name not in used and sha(f.read_bytes()) == manifest[name]["sha256"],
                        "Release",
                    )
                    used.add(name)
                obj = read(path)
                cfg = config(s, k, mode, SimpleNamespace(digest=sig), metadata(frozen, s, k))
                check(obj["config"] == cfg, "Inputs")
                check(read(proof) == receipt(path, "development", obj["records"]), "Replay")
                for i, (r, c) in enumerate(zip(obj["records"], scenes, strict=True)):
                    commands(r, i, "unified")
                    check(effective(r, mode) == r["effective_sha256"], "Actual input")
                    w.writerow([mode, k, s, i, c["kind"], r["first_hit"]])
    check(set(manifest) == used and len(used) == 144, "Missing trials")
    return output.getvalue()


def decode(text):
    data = csv.reader(io.StringIO(text))
    check(tuple(next(data)) == COLUMNS, "Columns")
    cases, sig = read_cases("practice")
    witnesses = read(FOLDER / "practice-check.json")
    check(witnesses["source"] == sig, "Goals")
    panels = {}
    n = 0
    for mode in PRACTICE:
        d = witnesses["modes"][mode]
        check(
            d["solved"] == len(d["first"]) == len(cases)
            and min(d["first"]) > 0
            and max(d["first"]) <= 75
            and d["maximum"] <= 1,
            "Feasibility",
        )
        panels[mode] = {}
        for k in TRIALS:
            table = np.empty((len(cases), len(FITS)), int)
            for j, s in enumerate(FITS):
                for i, c in enumerate(cases):
                    *prefix, t = next(data)
                    check(prefix == [mode, k, str(s), str(i), c["kind"]], "Task")
                    table[i, j] = int(t)
                    n += 1
            check(0 <= table.min() <= table.max() <= 90, "Limits")
            panels[mode][k] = table
    check(n == TOTAL and next(data, None) is None, "Grid")
    return panels


def report(text):
    methods = {}
    panels = decode(text)
    for k in TRIALS:
        points = cost = 0
        cells = {}
        for mode, tables in panels.items():
            x = tables[k]
            w = 2 if mode == "nominal" else 1
            points += w * int(hits(x, 50).sum() + 2 * hits(x, 90).sum())
            cost += w * int(np.where(x > 0, x, 90).sum())
            cells[mode] = dict(
                **describe(x, 90),
                changes={str(t): pair(x, tables["original"], t) for t in (25, 50, 90)},
            )
        methods[k] = dict(points=points, cost=cost, panels=cells)
    return dict(ledger=sha(text.encode()), trials=TOTAL, methods=methods, selected=rank(methods))


def main(raw, write):
    check(raw or not write, "Require all traces")
    text = extract(raw) if raw else LEDGER.read_text()
    result = report(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, result, write)
    for k, v in result["methods"].items():
        print(k, v["points"], v["cost"], [q["solved"] for q in v["panels"].values()])
    print("Selected", result["selected"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
