"""Rebuild the paired practice screen for conservative path selection."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fiber.placement import TRIALS as PENALTY
from fiber.spans import OPTIONS
from fiber.uncertainty import KEEP, REPEATS, TRIALS

from .exploration import trial
from .placement_report import HEAD, PANELS, prefix, rank, sources
from .spans_report import expected
from .transcript import DOCS, FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_lock import lock
from .transfer_report import describe, hits, pair
from .uncertainty import MODES, OUT, config

FOLDER = DOCS / "uncertainty"
LEDGER = FOLDER / "practice.csv"
SUMMARY = FOLDER / "practice.json"
TOTAL = 27648


def metadata(data, step, k, s, device):
    who = (
        data["policies"][str(s)]["unified"].copy()
        if step == 5
        else expected(data, "", "", s, "long25", OPTIONS["long25"])["policy"]
    )
    who["device"] = device
    if k != "plain":
        who["placement"] = asdict(PENALTY["wide"])
    if TRIALS[k] is not None:
        who["uncertainty"] = dict(**asdict(TRIALS[k]), paths=KEEP, checks=REPEATS)
    return who


def extract(raw):
    manifest = inventory("unified-uncertainty")
    used = set()
    data, _ = lock()
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(("step", *HEAD))
    source = sources()
    for step in MODES:
        for p in PANELS:
            tasks, sig = source[p]
            for k in TRIALS:
                for s in FITS:
                    path = raw / p / str(step) / str(s) / (k + ".json")
                    proof = path.with_suffix(".verified.json")
                    for f in (path, proof):
                        addr = str(OUT / f.relative_to(raw))
                        check(
                            addr not in used and sha(f.read_bytes()) == manifest[addr]["sha256"],
                            "Manifest",
                        )
                        used.add(addr)
                    obj = read(path)
                    cfg = config(step, k, p, s, sig, metadata(data, step, k, s, "cpu"))
                    check(cfg == obj["config"], "Search")
                    check(
                        read(proof) == receipt(path, "development", obj["records"]), "Verification"
                    )
                    for r, c in zip(obj["records"], tasks, strict=True):
                        check(all(r[t] == c[t] for t in ("episode", "row", "start")), "Task")
                        w.writerow((step, *prefix(p, k, s, c), trial(r, 2, 90)))
    check(used == set(manifest) and len(used) == 288, "Grid")
    return text.getvalue()


def decode(text):
    rows = csv.reader(io.StringIO(text))
    check(tuple(next(rows)) == ("step", *HEAD), "Columns")
    info = sources()
    tables = {}
    n = 0
    for step in MODES:
        for p in PANELS:
            cases, _ = info[p]
            group = {}
            for k in TRIALS:
                a = np.empty((len(cases), len(FITS)), int)
                for j, s in enumerate(FITS):
                    for i, r in enumerate(cases):
                        *keys, t = next(rows)
                        check(keys == list(map(str, (step, *prefix(p, k, s, r)))), "Identity")
                        a[i, j] = int(t)
                        n += 1
                check(a.min() >= 0 and a.max() <= 90, "Budget")
                group[k] = a
            tables[step, p] = group
    check(next(rows, None) is None and n == TOTAL, "Counts")
    return tables


def score(a):
    return int(sum(hits(a, t).sum() * w for t, w in [(25, 1), (50, 1), (90, 4)])), int(
        np.where(a == 0, 90, a).sum()
    )


def report(text):
    data = decode(text)
    results = {}
    for k in TRIALS:
        points = cost = 0
        panels = {}
        for (step, p), table in data.items():
            a = table[k]
            w = 2 if p == "archived" else 1
            x, y = score(a)
            points += w * x
            cost += w * y
            panels[f"{p}_{step}"] = dict(
                **describe(a, 90),
                versus={
                    c: {str(t): pair(a, table[c], t) for t in (25, 50, 90)}
                    for c in ("plain", "visible", "nominal")
                },
            )
        results[k] = dict(points=points, cost=cost, panels=panels)
    return dict(ledger=sha(text.encode()), total=TOTAL, selected=rank(results), methods=results)


def main(raw, write):
    check(raw or not write, "Need actions")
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
