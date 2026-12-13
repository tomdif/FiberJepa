"""Verify and grade both prespecified stages from raw actions or immutable ledgers."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .ticks import calls
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, pair
from .turn_lock import (
    ADJUST,
    CROSS,
    EXTERNAL,
    METHODS,
    OUT,
    PEERS,
    RANDOM,
    REFERENCE,
    REPS,
    SEEDS,
    TESTS,
    TOTAL,
    N,
    config,
    filename,
    lock,
)
from .turn_reference import selected
from .turn_return import BUDGET, FOLDER, GROUPS, read_cases
from .turn_test import commands

FIELDS = ("method", "fit", "index", "group", "first", "length", "outside", "maximum", "digest")
BASE = FOLDER / "outcomes.csv"
EXTRA = FOLDER / "reference.csv"


def reference(item, idx):
    check(idx == item["index"] and item["calls"] == calls(BUDGET), "Reference timing")
    check(
        len(item["solves"]) > 0 and item["seconds"] > 0 and len(item["chunk"]) == 64, "Solver trace"
    )
    lengths = [5 * min(s["horizon"], 2) for s in item["solves"] if s["level"] == 1]
    check(lengths == [10] * 8 + [5, 5], "Execution horizons")
    u = np.asarray(item["actions"], dtype=item["dtype"])
    check(u.shape == (BUDGET, 2) and np.isfinite(u).all() and u.dtype.kind == "f", "Actions")
    check(sha(u.tobytes()) == item["digest"], "Action digest")
    h = item["hits"]
    check(h == sorted(set(h)) and all(0 < t <= BUDGET for t in h), "Hits")
    check(item["first"] == (h[0] if h else 0), "First")
    return u[: item["first"] or BUDGET]


def shape(external):
    if external:
        return PEERS, SEEDS, selected(False), REFERENCE, "unified-reference"
    return METHODS, FITS, list(range(N)), OUT, "unified-turn"


def extract(raw, external):
    design, key = lock()
    cases, _ = read_cases("independent")
    methods, seeds, ids, root, tag = shape(external)
    manifest = inventory(tag)
    visited = set()

    def checked(rel):
        p = raw / rel
        name = str(root / rel)
        check(sha(p.read_bytes()) == manifest[name]["sha256"] and name not in visited, "Trace")
        visited.add(name)
        return read(p)

    dest = io.StringIO()
    w = csv.writer(dest, lineterminator="\n")
    w.writerow(FIELDS)
    for k in methods:
        for s in seeds:
            if external:
                name = f"{k}_{s}.json"
                d = checked(name)
                cfg = d["config"]
                expect = dict(
                    **design["reference"][name],
                    panel="independent",
                    lock=key,
                    source=design["source"],
                    indices=ids,
                    generator=design["files"]["experiments/shared/turn_reference.py"],
                )
                check(
                    all(cfg[t] == v for t, v in expect.items()) and cfg["parameters"] > 0,
                    "Reference",
                )
                rows = d["rows"]
            else:
                f = filename(k, s)
                d = checked(f)
                rows = d["records"]
                check(d["config"] == config(design, key, k, s), "Policy mismatch")
                check(
                    checked(f.with_suffix(".verified.json")) == receipt(raw / f, key, rows),
                    "Replay receipt",
                )
            for item, i in zip(rows, ids, strict=True):
                if external:
                    u = reference(item, i)
                    t, sig = item["first"], item["digest"]
                else:
                    u = commands(item, i, k)
                    t, sig = item["first_hit"], item["actions_sha256"]
                excess = (np.abs(u) > 1.000001).any(1)
                w.writerow(
                    [
                        k,
                        s,
                        i,
                        cases[i]["kind"],
                        t,
                        len(u),
                        int(excess.sum()),
                        float(np.abs(u).max()),
                        sig,
                    ]
                )
    check(visited == set(manifest), "Release set")
    return dest.getvalue()


def decode(text, external):
    methods, seeds, ids, _, _ = shape(external)
    cases, _ = read_cases("independent")
    rows = csv.DictReader(io.StringIO(text))
    check(tuple(rows.fieldnames) == FIELDS, "Header")
    by_method = {}
    diagnostics = {}
    total = 0
    for k in methods:
        outcomes = np.zeros((len(ids), len(seeds)), np.int16)
        count = steps = length = 0
        peak = 0.0
        for j, s in enumerate(seeds):
            for r, i in enumerate(ids):
                z = next(rows)
                check(
                    (z["method"], int(z["fit"]), int(z["index"]), z["group"])
                    == (k, s, i, cases[i]["kind"]),
                    "Pairing",
                )
                f, n, o = (int(z[t]) for t in ("first", "length", "outside"))
                m = float(z["maximum"])
                check(0 <= f <= BUDGET and (f or BUDGET) == n and 0 <= o <= n, "Budget")
                check(np.isfinite(m) and m >= 0 and (m > 1.000001) == bool(o), "Action range")
                check(len(bytes.fromhex(z["digest"])) == 32, "Hash")
                outcomes[r, j] = f
                length += n
                steps += o
                count += int(o > 0)
                peak = max(peak, m)
                total += 1
        by_method[k] = outcomes
        diagnostics[k] = dict(
            commands=length, commands_outside=steps, trials_outside=count, maximum=peak
        )
    check(next(rows, None) is None and total == (EXTERNAL if external else TOTAL), "Full panel")
    return by_method, np.array(ids), diagnostics


def bootstrap(a, b, rng, reps=REPS):
    """Resample whole starts within motion strata using counts of net wins over three fits."""
    check(a.shape == b.shape and a.shape[1] == 3 and len(a) % 4 == 0, "Balanced pairing")
    d = (a > 0).sum(1) - (b > 0).sum(1)
    sample = np.zeros(reps, dtype=np.int64)
    for block in np.split(d, 4):
        hist = np.bincount(block + 3, minlength=7)
        sample += rng.multinomial(len(block), hist / len(block), size=reps) @ np.arange(-3, 4)
    x = 100 * sample / a.size

    def interval(level):
        tail = (1 - level) / 2
        return np.quantile(x, [tail, 1 - tail], method="linear").round(7).tolist()

    band = interval(ADJUST)
    return dict(
        pp=round(float(100 * d.sum() / a.size), 7),
        ci95=interval(0.95),
        adjusted=band,
        better=int((d > 0).sum()),
        worse=int((d < 0).sum()),
        supported=bool(band[0] > 0),
        reverse=bool(band[1] < 0),
    )


def report(text, extra=None, reps=REPS):
    table, idx, diag = decode(text, False)
    groups = {k: np.flatnonzero(idx // 256 == j) for j, k in enumerate(GROUPS)}
    rng = np.random.default_rng(RANDOM)

    def stats(a, b, matched):
        z = bootstrap(a, b, rng, reps)
        if matched:
            z["differences"] = {str(t): pair(a, b, t) for t in (25, 50, 60, 75, 80, 85, 90)}
        return z

    if extra is None:
        return dict(
            ledger=sha(text.encode()),
            level=ADJUST,
            trials=TOTAL,
            range_audit=diag,
            methods={
                k: dict(
                    **describe(a, BUDGET),
                    groups={g: describe(a[i], BUDGET) for g, i in groups.items()},
                )
                for k, a in table.items()
            },
            tests={k + "-" + c: stats(table[k], table[c], True) for k, c in TESTS},
        )
    # Advance the same RNG past the first ten contrasts before testing the subset.
    for k, c in TESTS:
        bootstrap(table[k], table[c], rng, reps)
    peers, ids, audit = decode(extra, True)
    # Keep all three runs of each start together. The two seed lists are distinct.
    subset = {k: table[k][ids] for k in METHODS} | peers
    order = np.argsort(ids)
    return dict(
        ledger=sha(extra.encode()),
        base=sha(text.encode()),
        level=ADJUST,
        trials=EXTERNAL,
        range_audit=audit,
        methods={
            k: dict(
                **describe(a, BUDGET),
                groups={g: describe(a[ids // 256 == j], BUDGET) for j, g in enumerate(GROUPS)},
            )
            for k, a in subset.items()
        },
        tests={k + "-" + c: stats(subset[k][order], subset[c][order], False) for k, c in CROSS},
    )


def main(raw, external, write):
    lock()
    check(raw or not write, "Use full traces to write results")
    ledger = EXTRA if external else BASE
    summary = FOLDER / ("reference.json" if external else "summary.json")
    text = extract(raw, external) if raw else ledger.read_text()
    if external:
        base = BASE.read_text()
        check(sha(base.encode()) == read(FOLDER / "summary.json")["ledger"], "Base ledger")
        result = report(base, text)
    else:
        result = report(text)
    emit(ledger, text, write)
    emit(summary, result, write)
    for k, r in result["methods"].items():
        print(
            k,
            r["solved"],
            r["attempts"],
            r["by_command"][74],
            r["capped_mean"],
            [v["solved"] for v in r["groups"].values()],
        )
    for k, z in result["tests"].items():
        print(k, z["pp"], z["adjusted"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--external", action="store_true")
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
