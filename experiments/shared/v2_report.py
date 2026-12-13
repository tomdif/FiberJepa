"""Verify joint-controller ledgers and estimate paired, case-level effects."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import v2_panels as env
from .combined_report import comparison
from .transcript import DOCS, FITS, ROOT, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, hits, pair
from .v2_lock import PANELS, REPS, STEPS, STUDIES, config, filename, grid, lock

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
    "shared_prefix",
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
    for p, t, k, s in grid(name):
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
            u = env.audit(r, p, i)
            prefix = ""
            if p == "shift" and k in ("ordinary", "paired"):
                a = np.asarray(r["actions"], dtype="<f4")
                prefix = sha(a[: 40 + t].tobytes() + u[: 40 + t].tobytes())
            writer.writerow(
                (
                    *fields(p, t, k, s, i),
                    r["first_hit"],
                    r["actions_sha256"],
                    r["applied_sha256"],
                    prefix,
                )
            )
    check(used == set(bundle), "Unused files")
    return output.getvalue()


def decode(text, name):
    stream = csv.reader(io.StringIO(text))
    check(tuple(next(stream)) == FIELDS, "Header")
    panels = {}
    shared = {}
    for p, t, k, s in grid(name):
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
            prefix = record[12]
            if p == "shift" and k in ("ordinary", "paired"):
                check(len(bytes.fromhex(prefix)) == 32, "Missing common prefix")
                value = (prefix, hit if hit <= 40 + t else 0)
                if k == "ordinary":
                    shared[t, s, i] = value
                else:
                    check(shared.pop((t, s, i)) == value, "Nonidentical pre-intervention stream")
            else:
                check(not prefix, "Unexpected prefix")
            rows[k][i, FITS.index(s)] = hit
    check(not shared and next(stream, None) is None, "Incomplete prefix pairs or extra outcomes")
    return panels


def strata(p):
    labels = {}
    for i in range(env.COUNTS[p]):
        key = (env.identity(p, i)[-1], i % 4 if p in env.ACTUATION else None)
        labels.setdefault(key, []).append(i)
    return [np.asarray(q, dtype=np.int64) for q in labels.values()]


def comparison_data(label, t, left, right, tables):
    pieces = {
        "novel": ["short", "corner"],
        "tilt_novel": ["tilt_short", "tilt_corner"],
        "common": ["shift"],
    }.get(label, [label])
    blocks = []
    offset = 0
    for p in pieces:
        blocks.extend([b + offset for b in strata(p)])
        offset += env.COUNTS[p]
    a, b = (np.concatenate([tables[p, t][k] for p in pieces]) for k in (left, right))
    return a, b, blocks


def surviving(a, b, t, blocks, rng, count, reps):
    """Resample the number of unfinished fits and their paired differences jointly."""
    check(t in STEPS and a.shape == b.shape and a.shape[1] == 3, "Correspondence")
    active = ~hits(a, 40 + t)
    check(
        np.array_equal(active, ~hits(b, 40 + t)) and np.array_equal(a[~active], b[~active]),
        "Different starts",
    )
    check(np.array_equal(np.sort(np.concatenate(blocks)), np.arange(len(a))), "Blocks")
    n = active.sum(1)
    x = (a > 0) & active
    y = (b > 0) & active
    delta = x.sum(1) - y.sum(1)
    trials = np.zeros((reps, 2), np.int64)
    for ids in blocks:
        categories, weights = np.unique(
            np.stack((delta[ids], n[ids]), 1), axis=0, return_counts=True
        )
        trials += rng.multinomial(len(ids), weights / len(ids), size=reps) @ categories
    check(int(n.sum()) > 0 and trials[:, 1].min() > 0, "Empty survivor set")
    draws = trials[:, 0] * 100 / trials[:, 1]
    tail = 0.05 / (2 * count)

    def band(q):
        return np.quantile(draws, [q, 1 - q], method="linear").round(7).tolist()

    lo, hi = band(tail)
    return dict(
        **{k: v for k, v in pair(a, b, 90).items() if k != "pp"},
        pp=round(100 * int(delta.sum()) / int(n.sum()), 7),
        attempts=int(n.sum()),
        cases=int((n > 0).sum()),
        same_history=40 + t,
        first_solved=int(x.sum()),
        second_solved=int(y.sum()),
        limit=90,
        margin=0,
        ci95=band(0.025),
        adjusted=[lo, hi],
        above_margin=lo > 0,
        gain=lo > 0,
        loss=hi < 0,
        remaining_by_fit=active.sum(0).tolist(),
    )


def summarize(p, table):
    groups = {}
    for i in range(env.COUNTS[p]):
        groups.setdefault(env.identity(p, i)[-1], []).append(i)
    budget = env.BUDGET[p]
    refs = ["previous"] + (["ordinary"] if p in env.ACTUATION else ["v2"])
    times = sorted({25, 50, budget, *([40, 45, 60] if p in env.ACTUATION else [])})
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
    tables = decode(text, name)
    panels = {p: {str(t): summarize(p, tables[p, t]) for t in STEPS} for p in PANELS[name]}
    rng = np.random.default_rng(doc["random"])
    count = len(doc["tests"])
    tests = []
    for t, label, left, right, by, margin in doc["tests"]:
        a, b, blocks = comparison_data(label, t, left, right, tables)
        if label == "common":
            stats = surviving(a, b, t, blocks, rng, count, reps)
        else:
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
        estimator=doc["estimator"],
        reps=reps,
        level=1 - doc["alpha"] / count,
        primary=tests,
        panels=panels,
    )


def run(name, raw, write):
    check(raw or not write, "Recording requires the complete archive")
    doc, key = lock(name)
    ledger = DOCS / name / "outcomes.csv"
    out = DOCS / name / "summary.json"
    text = extract(raw, doc, key) if raw else ledger.read_text()
    report = analyze(text, doc, key)
    emit(ledger, text, write)
    emit(out, report, write)
    print(name, report["attempts"], report["estimator"], report["ledger"])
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
    parser.add_argument("name", choices=STUDIES)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
