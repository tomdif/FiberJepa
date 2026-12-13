"""Descriptive regression on the original short cases after the primary study."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import challenge
from . import confirm_report as prior
from .challenge import BATCH, SIZES, SOURCE, digest, draws
from .transcript import FITS, ROOT, check, check_trial, counts, emit, inventory, read, sha
from .transfer import filename, receipt
from .transfer_draw import BASE
from .transfer_lock import SHORT, lock

LEDGER = BASE / "short.csv"
SUMMARY = BASE / "short.json"
OUT = ROOT / "transfer-short"
LABELS = (*prior.KEY, *(f"unified_{s}" for s in FITS))


def extract(raw, table):
    previous, original = challenge.lock()
    frozen, key = lock()
    check(frozen["original"] == previous["inputs"], "Changed design")
    manifest = inventory("unified-short")
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(LABELS)
    seen = set()
    for panel, task in SOURCE.items():
        reference = table[panel]
        first = {}
        for s in FITS:
            f = raw / filename(panel, s, "unified")
            proof = f.with_suffix(".verified.json")
            for file in (f, proof):
                name = str(OUT / file.relative_to(raw))
                check(digest(file) == manifest[name]["sha256"], "Full trace")
                seen.add(name)
            obj = read(f)
            expected = dict(
                task=task,
                n=SIZES[panel],
                panel=panel,
                seed=s,
                variant="unified",
                budget=50,
                offset=25,
                history=False,
                batch=BATCH,
                smoke=False,
                lock=key,
                original_lock=original,
                policy=frozen["policies"][str(s)]["unified"],
            )
            check(obj["config"] == expected, "Different inputs, model or protocol")
            records = obj["records"]
            check(read(proof) == receipt(f, key, records), "Native replay")
            row = []
            for c, v in zip(reference, records, strict=True):
                i, e, t, h = check_trial(v, task)
                check((i, e, t) == (c["row"], c["episode"], c["start"]), "Goal mismatch")
                row.append(h)
            first[s] = row
            check(counts(row) == obj["summary"], "Local summary")
        for i, c in enumerate(reference):
            w.writerow([*(c[k] for k in prior.KEY), *(first[s][i] for s in FITS)])
    check(len(seen) == 48 and seen == set(manifest), "Complete set")
    return text.getvalue()


def decode(text, table):
    rows = csv.DictReader(io.StringIO(text))
    check(tuple(rows.fieldnames) == LABELS, "Column names")
    arrays = {}
    for panel, cases in table.items():
        block = [next(rows) for _ in cases]
        for r, c in zip(block, cases, strict=True):
            check(all(r[k] == str(c[k]) for k in prior.KEY), "Row mismatch")
        a = np.array([[int(r[f"unified_{s}"]) for s in FITS] for r in block])
        check(a.shape == (SIZES[panel], 3) and a.min() >= 0 and a.max() <= 50, "First hits")
        arrays[panel] = a
    check(next(rows, None) is None and sum(a.size for a in arrays.values()) == SHORT, "Schedule")
    return arrays


def report(text, table):
    original, first = challenge.lock()
    frozen, key = lock()
    primary = prior.CSV.read_text()
    check(
        sha(primary.encode()) == read(prior.RESULT)["ledger"]
        and frozen["original"] == original["inputs"],
        "Changed primary results or design",
    )
    values = prior.decode(primary, table)
    for p, a in decode(text, table).items():
        values[p]["unified"] = a
    groups = prior.panels(values, table)
    for p in ("reserve", "all"):
        targets = prior.RESERVE if p == "reserve" else SOURCE
        groups[p] = {
            k: np.vstack([values[t][k] for t in targets]) for k in (*prior.INTERNAL, "unified")
        }
    out = {}
    for p, group in groups.items():
        a = group["unified"]
        out[p] = dict(
            cases=len(a),
            unified=prior.record(a),
            against={k: prior.paired(a, v) for k, v in group.items() if k != "unified"},
        )
    return dict(
        original=first,
        registration=key,
        ledger=sha(text.encode()),
        primary=sha(primary.encode()),
        trials=SHORT,
        panels=out,
    )


def main(raw, write):
    check(raw or not write, "Require native traces")
    table = draws()
    text = extract(raw, table) if raw else LEDGER.read_text()
    summary = report(text, table)
    emit(LEDGER, text, write)
    emit(SUMMARY, summary, write)
    for p, v in summary["panels"].items():
        print(
            p,
            v["cases"],
            v["unified"]["by"][24],
            v["unified"]["solved"],
            v["against"]["shared"]["by50"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
