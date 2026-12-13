"""Verify the eight public clocks and compare every first hit against released references."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .exploration import trial
from .horizon_report import KEYS, TASKS, reference
from .interval_lock import FOLDER, lock, relative
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_draw import BASE
from .transfer_lock import lock as base_lock
from .transfer_report import describe, pair
from .turn_methods import EXTRA, PUBLIC
from .turn_public import OUT, config
from .turn_return import FOLDER as RETURN

LEDGER = RETURN / "public.csv"
SUMMARY = RETURN / "public.json"
PREFIX = RETURN / "public-prefix.json"
HEADER = (*KEYS, *(f"{k}_{s}" for k in PUBLIC for s in FITS))
SEEDS = (42, 43, 44)


def extract(raw):
    data, key = lock()
    base, _ = base_lock()
    seen = set()
    audit = dict(pairs=0, commands=0, changed=[])
    records = reference()
    manifest = inventory("unified-clock")
    for p, (offset, limit) in TASKS.items():
        cases = [r for r in records if r["task"] == p]
        for s in FITS:
            baseline = {}
            for k in PUBLIC:
                f = relative(p, s, k)
                source = raw / f
                proof = source.with_suffix(".verified.json")
                for q in (source, proof):
                    name = str(OUT / q.relative_to(raw))
                    check(
                        name not in seen and sha(q.read_bytes()) == manifest[name]["sha256"],
                        "Manifest",
                    )
                    seen.add(name)
                obj = read(source)
                check(obj["config"] == config(data, key, base, p, s, k), "Policy")
                rows = obj["records"]
                check(read(proof) == receipt(source, key, rows), "Replay")
                for i, (q, c) in enumerate(zip(rows, cases, strict=True)):
                    expected = (i * (offset + 1), int(c["source_episode"]), int(c["start"]))
                    check(
                        (q["row"], q["episode"], q["start"]) == expected and int(c["case"]) == i,
                        "Order",
                    )
                    c[f"{k}_{s}"] = trial(q, 5 if p == "cube" else 2, limit)
                    if k in EXTRA:
                        earlier = baseline[k.removesuffix("_final")][i]
                        x = np.asarray(q["actions"][: limit - 5])
                        y = np.asarray(earlier["actions"][: limit - 5])
                        check(x.shape == y.shape, "Unequal prefix lengths")
                        audit["pairs"] += 1
                        audit["commands"] += len(x)
                        if not np.array_equal(x, y):
                            d = np.abs(x - y)
                            audit["changed"].append(
                                dict(
                                    task=p,
                                    fit=s,
                                    case=i,
                                    method=k,
                                    first=int(np.nonzero(d)[0][0]) + 1,
                                    values=int((d > 0).sum()),
                                    maximum=float(d.max()),
                                    hit=q["first_hit"],
                                    other=earlier["first_hit"],
                                )
                            )
                baseline[k] = rows
    check(set(manifest) == seen and len(seen) == 144, "Incomplete")
    dest = io.StringIO()
    w = csv.writer(dest, lineterminator="\n")
    w.writerow(HEADER)
    for r in records:
        w.writerow([r[t] for t in HEADER])
    return dest.getvalue(), audit


def grade(text):
    rows = csv.DictReader(io.StringIO(text))
    check(tuple(rows.fieldnames) == HEADER, "Header")
    old = csv.DictReader((FOLDER / "public.csv").read_text().splitlines())
    fast = csv.DictReader((BASE / "public-horizon.csv").read_text().splitlines())
    panels = {k: [] for k in TASKS}
    for r, c, o, f in zip(rows, reference(), old, fast, strict=True):
        check(all(r[t] == c[t] == o[t] == f[t] for t in KEYS), "Unmatched tasks")
        panels[r["task"]].append(
            {**c, **o, **r, **{"previous_" + str(s): f[f"unified_{s}"] for s in FITS}}
        )
    methods = {k: FITS for k in (*PUBLIC, "selected", "previous", "fiber")}
    methods.update(hjepa=SEEDS, lewm=SEEDS)
    results = {}
    totals = {k: 0 for k in methods}
    for p, cases in panels.items():
        limit = TASKS[p][1]
        matrix = {
            k: np.array([[int(r[f"{k}_{s}"] or 0) for s in seeds] for r in cases])
            for k, seeds in methods.items()
        }
        check(
            all(a.shape == (50, 3) and a.min() >= 0 and a.max() <= limit for a in matrix.values()),
            "Range",
        )
        comparisons = [
            ("rolling", "selected"),
            ("unified", "previous"),
            ("wide", "unified"),
            ("late", "rolling"),
            ("both", "late"),
        ]
        comparisons.extend((k, k.removesuffix("_final")) for k in EXTRA)
        for k in EXTRA:

            def early(a):
                return np.where(a <= limit - 5, a, 0)

            check(
                np.array_equal(early(matrix[k]), early(matrix[k.removesuffix("_final")])),
                "Early hit mismatch",
            )
        results[p] = dict(
            methods={k: describe(a, limit) for k, a in matrix.items()},
            paired={
                k + "-" + b: dict(
                    **pair(matrix[k], matrix[b], limit),
                    times_changed=int((matrix[k] != matrix[b]).sum()),
                )
                for k, b in comparisons
            },
        )
        for k, a in matrix.items():
            totals[k] += int((a > 0).sum())
    return dict(trials=3600, ledger=sha(text.encode()), totals=totals, tasks=results)


def main(raw, write):
    check(raw or not write, "Require all traces")
    text, audit = extract(raw) if raw else (LEDGER.read_text(), read(PREFIX))
    check(audit["pairs"] == 1350 and audit["commands"] > 0, "Complete prefix check")
    result = grade(text)
    result["prefix"] = audit
    emit(PREFIX, audit, write)
    emit(LEDGER, text, write)
    emit(SUMMARY, result, write)
    for k, v in result["totals"].items():
        print(k, *[r["methods"][k]["solved"] for r in result["tasks"].values()], v)
    for k, v in result["tasks"].items():
        print(k, {n: q["times_changed"] for n, q in v["paired"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
