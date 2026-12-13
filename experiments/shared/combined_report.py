"""Recreate the cross-domain analysis from released logs or the checked compact ledger."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .combined_lock import (
    ALPHA,
    FITS,
    HOME,
    OUT,
    PANELS,
    RANDOM,
    REPS,
    STEPS,
    TOTAL,
    arms,
    config,
    filename,
    grid,
    lock,
)
from .combined_panels import BUDGET, SIZES, audit, identity
from .transcript import check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, hits, pair

LEDGER = HOME / "outcomes.csv"
REPORT = HOME / "summary.json"
HEADER = (
    "panel",
    "interval",
    "method",
    "fit",
    "index",
    "group",
    "episode",
    "start",
    "row",
    "first",
    "requests",
    "applied",
)


def fields(p, t, k, s, i):
    row, episode, start, group = identity(p, i)
    return p, t, k, s, i, group, episode, start, row


def extract(raw, study, key):
    bundle = inventory("unified-combined")
    seen = set()

    def verified(rel):
        name = str(OUT / rel)
        path = raw / rel
        check(name not in seen and sha(path.read_bytes()) == bundle[name]["sha256"], "File")
        seen.add(name)
        return read(path)

    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for p, t, k, s in grid(study["selected"]):
        rel = filename(p, t, k, s)
        doc = verified(rel)
        records = doc["records"]
        check(
            len(records) == SIZES[p] and doc["config"] == config(study, key, p, t, k, s),
            "Configuration",
        )
        check(
            verified(rel.with_suffix(".verified.json")) == receipt(raw / rel, key, records),
            "No physical replay",
        )
        for i, row in enumerate(records):
            audit(row, p, i)
            writer.writerow(
                (
                    *fields(p, t, k, s, i),
                    row["first_hit"],
                    row["actions_sha256"],
                    row["applied_sha256"],
                )
            )
    check(seen == set(bundle), "Unaccounted files")
    return stream.getvalue()


def decode(text, selected):
    stream = csv.reader(io.StringIO(text))
    check(tuple(next(stream)) == HEADER, "Columns")
    tables = {}
    total = 0
    for p, t, k, s in grid(selected):
        group = tables.setdefault((p, t), {})
        if k not in group:
            group[k] = np.zeros((SIZES[p], len(FITS)), dtype=np.int64)
        col = FITS.index(s)
        for i in range(SIZES[p]):
            row = next(stream)
            check(
                tuple(row[:-3]) == tuple(map(str, fields(p, t, k, s, i))), "Row order or identity"
            )
            first = int(row[-3])
            check(
                0 <= first <= BUDGET[p] and all(len(bytes.fromhex(x)) == 32 for x in row[-2:]),
                "First hit or hash",
            )
            group[k][i, col] = first
            total += 1
    check(next(stream, None) is None and total == TOTAL, "Incomplete ledger")
    return tables


def strata(panel):
    groups = 4 if panel in PANELS[:4] else 2
    cycle = 4 if panel in PANELS[:2] else 2 if panel in PANELS[2:4] else 1
    blocks = np.split(np.arange(SIZES[panel]), groups)
    for block in blocks:
        check(len({identity(panel, i)[3] for i in block}) == 1, "Mixed groups")
        for i in range(cycle):
            yield block[i::cycle]


def comparison(a, b, limit, margin, blocks, rng, n, reps):
    check(a.shape == b.shape and a.shape[1] == len(FITS), "Pairing")
    check(np.array_equal(np.sort(np.concatenate(blocks)), np.arange(len(a))), "Sampling units")
    values = hits(a, limit).sum(1) - hits(b, limit).sum(1)
    draws = np.zeros(reps, np.int64)
    signs = np.arange(-3, 4)
    for ids in blocks:
        weights = np.bincount(values[ids] + 3, minlength=7) / len(ids)
        draws += rng.multinomial(len(ids), weights, size=reps) @ signs
    deltas = draws * 100 / a.size
    tail = ALPHA / (2 * n)

    def band(q):
        return np.quantile(deltas, [q, 1 - q], method="linear").round(7).tolist()

    lo, hi = band(tail)
    change = pair(a, b, limit)
    bound = None if change["losses"] else 100 * (1 - tail ** (1 / len(a)))
    above = bool(lo > margin and (margin >= 0 or bound is None or bound < -margin))
    return dict(
        **change,
        limit=limit,
        margin=margin,
        ci95=band(0.025),
        adjusted=[lo, hi],
        zero_loss_upper=None if bound is None else round(bound, 7),
        above_margin=above,
        gain=lo > 0,
        loss=hi < 0,
    )


def summarize(panel, table, selected):
    limit = BUDGET[panel]
    groups = {}
    for i in range(SIZES[panel]):
        groups.setdefault(identity(panel, i)[3], []).append(i)
    output = {}
    for k in arms(panel, selected):
        a = table[k]
        output[k] = dict(
            **describe(a, limit),
            against_earlier={str(t): pair(a, table["earlier"], t) for t in sorted({25, 50, limit})},
            groups={g: describe(a[indices], limit) for g, indices in groups.items()},
        )
    return output


def analyze(text, study, key, reps=REPS):
    selected = study["selected"]
    tables = decode(text, selected)
    results = {p: {str(t): summarize(p, tables[p, t], selected) for t in STEPS} for p in PANELS}
    rng = np.random.default_rng(RANDOM)
    tests = study["tests"]
    comparisons = []
    for t, p, left, right, d, m in tests:
        group = tables[p, t]
        result = comparison(group[left], group[right], d, m, list(strata(p)), rng, len(tests), reps)
        comparisons.append(dict(panel=p, interval=t, left=left, right=right, **result))
    return dict(
        registration=key,
        ledger=sha(text.encode()),
        selected=selected,
        total=TOTAL,
        distinct_cases=sum(v for k, v in SIZES.items() if k != "coupled"),
        replicates=reps,
        adjusted_level=1 - ALPHA / len(tests),
        panels=results,
        comparisons=comparisons,
    )


def run(raw, write):
    check(not write or raw is not None, "Trace audit required")
    study, key = lock()
    text = extract(raw, study, key) if raw is not None else LEDGER.read_text()
    result = analyze(text, study, key)
    emit(LEDGER, text, write)
    emit(REPORT, result, write)
    for v in result["comparisons"]:
        print(
            v["panel"],
            v["interval"],
            v["left"],
            v["right"],
            v["limit"],
            v["pp"],
            v["adjusted"],
            v["above_margin"],
        )
    print(result["total"], result["ledger"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    run(**vars(p.parse_args()))
