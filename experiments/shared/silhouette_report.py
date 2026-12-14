"""Verify paired contact ledgers and estimate paired, case-level effects."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import silhouette_panels as env
from .combined_report import comparison
from .silhouette_lock import NAME, REPS, STEPS, config, filename, grid, lock
from .transcript import DOCS, FITS, ROOT, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, hits, pair

FIELDS = (
    "panel",
    "interval",
    "fit",
    "method",
    "index",
    "group",
    "row",
    "episode",
    "start",
    "first",
    "requests",
    "applied",
)


def fields(p, t, k, s, i):
    r, ep, st, g = env.identity(p, i)
    return p, t, s, k, i, g, r, ep, st


def extract(raw, doc, key):
    name = doc["name"]
    bundle = inventory("unified-" + name)
    used = set()

    def get(rel):
        f = raw / rel
        addr = str(ROOT / name / rel)
        check(addr not in used and sha(f.read_bytes()) == bundle[addr]["sha256"], "Archive")
        used.add(addr)
        return read(f)

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for p, t, k, s in grid():
        rel = filename(p, t, k, s)
        log = get(rel)
        proof = get(rel.with_suffix(".verified.json"))
        records = log["records"]
        check(
            log["config"] == config(doc, key, p, t, k, s) and len(records) == env.COUNTS[p],
            "Settings",
        )
        check(proof == receipt(raw / rel, key, records), "Replay")
        for i, r in enumerate(records):
            env.audit(r, p, i)
            writer.writerow(
                (
                    *fields(p, t, k, s, i),
                    r["first_hit"],
                    r["actions_sha256"],
                    r["applied_sha256"],
                )
            )
    check(used == set(bundle), "Unused files")
    return output.getvalue()


def decode(text):
    stream = csv.reader(io.StringIO(text))
    check(tuple(next(stream)) == FIELDS, "Header")
    panels = {}
    for p, t, k, s in grid():
        rows = panels.setdefault((p, t), {})
        if k not in rows:
            rows[k] = np.zeros((env.COUNTS[p], len(FITS)), np.int16)
        for i in range(env.COUNTS[p]):
            record = next(stream)
            check(
                len(record) == len(FIELDS)
                and tuple(record[:9]) == tuple(map(str, fields(p, t, k, s, i))),
                "Index",
            )
            hit = int(record[9])
            check(
                0 <= hit <= env.BUDGET[p]
                and all(len(bytes.fromhex(a)) == 32 for a in record[10:12]),
                "First hit or digest",
            )
            rows[k][i, FITS.index(s)] = hit
    check(next(stream, None) is None, "Extra outcomes")
    return panels


def strata(p):
    labels = {}
    for i in range(env.COUNTS[p]):
        key = env.identity(p, i)[-1]
        labels.setdefault(key, []).append(i)
    return [np.asarray(q, dtype=np.int64) for q in labels.values()]


def comparison_data(label, t, left, right, tables):
    pieces = {
        "small": ["short", "corner"],
        "tilt_small": ["tilt_short", "tilt_corner"],
    }.get(label, [label])
    blocks = []
    offset = 0
    for p in pieces:
        blocks.extend([b + offset for b in strata(p)])
        offset += env.COUNTS[p]
    a, b = (np.concatenate([tables[p, t][k] for p in pieces]) for k in (left, right))
    return a, b, blocks


def summarize(p, table):
    groups = {}
    for i in range(env.COUNTS[p]):
        groups.setdefault(env.identity(p, i)[-1], []).append(i)
    budget = env.BUDGET[p]
    refs = ("v2", "signed")
    times = sorted({25, 50, budget})
    return {
        k: dict(
            **describe(a, budget),
            groups={g: describe(a[ix], budget) for g, ix in groups.items()},
            versus={
                ref: {str(t): pair(a, table[ref], t) for t in times} for ref in refs if ref != k
            },
        )
        for k, a in table.items()
    }


def analyze(text, doc, key, reps=REPS):
    name = doc["name"]
    tables = decode(text)
    panels = {p: {str(t): summarize(p, tables[p, t]) for t in STEPS} for p in env.PANELS}
    rng = np.random.default_rng(doc["random"])
    count = len(doc["tests"])
    tests = []
    for t, label, left, right, by, margin in doc["tests"]:
        a, b, blocks = comparison_data(label, t, left, right, tables)
        stats = comparison(a, b, by, margin, blocks, rng, count, reps)
        stats.update(
            attempts=a.size,
            cases=len(a),
            first_solved=int(hits(a, by).sum()),
            second_solved=int(hits(b, by).sum()),
        )
        tests.append(dict(step=t, panel=label, first=left, second=right, **stats))
    return dict(
        study=name,
        lock=key,
        ledger=sha(text.encode()),
        attempts=doc["total"],
        candidate=doc["primary"],
        mirror_minus_native={
            str(t): {
                k: {str(by): pair(a, tables["corner", t][k], by) for by in (25, 90)}
                for k, a in tables["mirror", t].items()
            }
            for t in STEPS
        },
        reps=reps,
        level=1 - doc["alpha"] / count,
        primary=tests,
        panels=panels,
    )


def run(raw, write):
    name = NAME
    check(raw or not write, "Recording requires the complete archive")
    doc, key = lock()
    ledger = DOCS / name / "outcomes.csv"
    out = DOCS / name / "summary.json"
    text = extract(raw, doc, key) if raw else ledger.read_text()
    report = analyze(text, doc, key)
    emit(ledger, text, write)
    emit(out, report, write)
    print(name, report["attempts"], report["candidate"], report["ledger"])
    for test in report["primary"]:
        print(
            *(
                test[k]
                for k in (
                    "step",
                    "panel",
                    "first",
                    "second",
                    "limit",
                    "first_solved",
                    "second_solved",
                    "attempts",
                    "pp",
                    "adjusted",
                    "above_margin",
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
