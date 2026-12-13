"""Verify all change trials and analyze individual starts with all three fits paired."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .actuation import CONDITIONS, FOLDER, effective
from .change_cases import N, cases
from .change_lock import LEVEL, OUT, RANDOM, REPS, TESTS, TOTAL, config, filename, lock
from .change_methods import METHODS
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, hits, pair
from .turn_return import BUDGET, GROUPS
from .turn_test import commands

LEDGER = FOLDER / "outcomes.csv"
SUMMARY = FOLDER / "summary.json"
COLUMNS = ("condition", "policy", "fit", "case", "kind", "hit")
TIMES = (25, 40, 50, 60, 75, 80, 85, 90)


def extract(raw):
    data, sig = lock()
    source, key = cases()
    check(data["source"] == key, "Changed sample")
    manifest = inventory("unified-change")
    used = set()
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for mode in CONDITIONS:
        for k in METHODS:
            for s in FITS:
                path = raw / filename(mode, k, s)
                proof = path.with_suffix(".verified.json")
                for p in (path, proof):
                    addr = str(OUT / p.relative_to(raw))
                    check(
                        addr not in used and sha(p.read_bytes()) == manifest[addr]["sha256"],
                        "Archive integrity",
                    )
                    used.add(addr)
                doc = read(path)
                check(doc["config"] == config(data, sig, mode, k, s), "Trace identity")
                rows = doc["records"]
                check(read(proof) == receipt(path, sig, rows), "Verification receipt")
                for i, (r, q) in enumerate(zip(rows, source, strict=True)):
                    commands(r, i, "unified")
                    check(r["effective_sha256"] == effective(r, mode), "Applied command hash")
                    writer.writerow((mode, k, s, i, q["kind"], r["first_hit"]))
    check(used == set(manifest) and len(used) == 2 * TOTAL // N, "File coverage")
    return out.getvalue()


def decode(text):
    reader = csv.reader(io.StringIO(text))
    check(tuple(next(reader)) == COLUMNS, "Header")
    source, _ = cases()
    tables = {}
    n = 0
    for mode in CONDITIONS:
        for k in METHODS:
            a = np.empty((N, len(FITS)), int)
            for j, s in enumerate(FITS):
                for i, q in enumerate(source):
                    *fields, t = next(reader)
                    check(fields == [mode, k, str(s), str(i), q["kind"]], "Trial pairing")
                    a[i, j] = int(t)
                    n += 1
            check(0 <= a.min() <= a.max() <= BUDGET, "Invalid command count")
            tables[mode, k] = a
    check(next(reader, None) is None and n == TOTAL, "Coverage")
    return tables


def compare(a, b, t, margin, rng, reps=REPS):
    """Sample whole cases, preserving the four sign combinations per motion group."""
    check(a.shape == b.shape and a.shape[1] == 3 and len(a) % 16 == 0, "Unbalanced")
    d = hits(a, t).sum(1) - hits(b, t).sum(1)
    sample = np.zeros(reps, dtype=np.int64)
    for group in np.split(d, 4):
        for j in range(4):
            block = group[j::4]
            p = np.bincount(block + 3, minlength=7) / len(block)
            sample += rng.multinomial(len(block), p, size=reps) @ np.arange(-3, 4)
    x = 100 * sample / a.size

    def bounds(level):
        tail = (1 - level) / 2
        return np.quantile(x, [tail, 1 - tail], method="linear").round(7).tolist()

    band = bounds(LEVEL)
    return dict(
        **pair(a, b, t),
        margin=margin,
        ci95=bounds(0.95),
        adjusted=band,
        above_margin=bool(band[0] > margin),
        gain=bool(band[0] > 0),
        loss=bool(band[1] < 0),
    )


def stats(a):
    return dict(
        **describe(a, BUDGET),
        groups={k: describe(v, BUDGET) for k, v in zip(GROUPS, np.split(a, 4), strict=True)},
    )


def remaining(a, b):
    """Descriptive only. These are selected survivors after exposure to different actions."""
    mask = ~(hits(a, 40) | hits(b, 40))
    return dict(
        still_open=int(mask.sum()),
        first_won=int((a[mask] > 0).sum()),
        second_won=int((b[mask] > 0).sum()),
        first_only=int((hits(a, 40) & ~hits(b, 40)).sum()),
        second_only=int((hits(b, 40) & ~hits(a, 40)).sum()),
    )


def report(text, reps=REPS):
    data, sig = lock()
    tables = decode(text)
    rng = np.random.default_rng(RANDOM)
    contrasts = []
    for mode, left, right, t, margin in TESTS:
        a, b = tables[mode, left], tables[mode, right]
        contrasts.append(
            dict(
                condition=mode,
                first=left,
                second=right,
                by=t,
                **compare(a, b, t, margin, rng, reps),
            )
        )
    details = {}
    for mode in CONDITIONS:
        comp = {}
        for v, u, other in (("5", "unified", "wide"), ("10", "early", "visible10")):
            pose, adapt, cal = "pose" + v, "adaptive" + v, "calibrate" + v
            for first, second in (
                (adapt, pose),
                (cal, u),
                (adapt, cal),
                (pose, other),
                (pose, u),
                (adapt, u),
            ):
                a, b = tables[mode, first], tables[mode, second]
                comp[first + "-" + second] = {str(t): pair(a, b, t) for t in TIMES}
                if mode == "shift":
                    comp[first + "-" + second]["after40"] = remaining(a, b)
        details[mode] = dict(policies={k: stats(tables[mode, k]) for k in METHODS}, pairs=comp)
    return dict(
        source=sig,
        ledger=sha(text.encode()),
        total=TOTAL,
        selected=data["selected"],
        correction=data["correction"],
        replicates=reps,
        level=LEVEL,
        primary=contrasts,
        details=details,
    )


def main(raw, write):
    check(raw or not write, "A full report requires all action records")
    text = extract(raw) if raw else LEDGER.read_text()
    result = report(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, result, write)
    for r in result["primary"]:
        print(
            r["condition"],
            r["first"],
            r["second"],
            r["by"],
            r["pp"],
            r["adjusted"],
            r["above_margin"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
