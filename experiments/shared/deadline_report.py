"""Paired time curves and the preselected per-deadline comparisons."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .deadline_lock import (
    BOOTSTRAP,
    LIMIT,
    OUT,
    REPS,
    SCHEDULES,
    TESTS,
    TOTAL,
    config,
    filename,
    grid,
    lock,
)
from .exploration import trial
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import PUSH, ROOM, receipt
from .transfer_report import clustered, describe, hits, pair
from .windows import FOLDER, SIZES, cases

LEDGER = FOLDER / "outcomes.csv"
PREFIX = FOLDER / "prefix.json"
SUMMARY = FOLDER / "summary.json"
IDENTITY = ("index", "row", "episode", "start", "family")
COLUMNS = ("panel", "method", "seed", *IDENTITY, "first")


def extract(root):
    data, key = lock()
    manifest = inventory("unified-deadlines")
    ledger = io.StringIO()
    w = csv.writer(ledger, lineterminator="\n")
    w.writerow(COLUMNS)
    proof = {}
    for p, s, k in grid():
        path = root / filename(p, s, k)
        trace = path.with_suffix(".verified.json")
        for file in (path, trace):
            name = str(OUT / file.relative_to(root))
            check(sha(file.read_bytes()) == manifest[name]["sha256"], "Release hash")
        obj = read(path)
        rec = obj["records"]
        check(receipt(path, key, rec) == read(trace), "Replay proof")
        check(obj["config"] == config(data, key, p, s, k), "Protocol mismatch")
        prefix = []
        for r, c in zip(rec, cases(p), strict=True):
            check(all(c[x] == r[x] for x in ("episode", "start", "row")), "Source")
            first = trial(r, 2, LIMIT[p])
            w.writerow([p, k, s, *(c[x] for x in IDENTITY), first])
            prefix.append(sha(np.asarray(r["actions"][:50], dtype="<f4").tobytes()))
        label = p + "_" + str(s)
        if k == SCHEDULES[0]:
            original = prefix
        proof.setdefault(label, {})[k] = dict(
            through50=sha("".join(prefix).encode()),
            different=[i for i, (a, b) in enumerate(zip(prefix, original, strict=True)) if a != b],
        )
    check(len(manifest) == 2 * len(grid()), "Extra files")
    return ledger.getvalue(), proof


def decode(text):
    data = csv.DictReader(io.StringIO(text))
    check(tuple(data.fieldnames) == COLUMNS, "Ledger format")
    out = {p: {k: np.empty((n, 3), int) for k in SCHEDULES} for p, n in SIZES.items()}
    n = 0
    for p, s, k in grid():
        for c in cases(p):
            r = next(data)
            check((r["panel"], int(r["seed"]), r["method"]) == (p, s, k), "Wrong series")
            check(all(int(r[x]) == c[x] for x in IDENTITY), "Source mismatch")
            age = int(r["first"])
            check(0 <= age <= LIMIT[p], "Deadline")
            out[p][k][c["index"], FITS.index(s)] = age
            n += 1
    check(n == TOTAL and next(data, None) is None, "Incomplete ledger")
    return out


def decision(delta, lower, threshold, groups):
    """Equal cluster sizes allow a conservative exact bound when no event differs."""
    if np.any(delta):
        return bool(lower > threshold), None
    sizes = np.unique(groups, return_counts=True)[1]
    if threshold < 0 and sizes.min() == sizes.max():
        upper = 100 * (1 - 0.01 ** (1 / len(sizes)))
        return upper < -threshold, round(upper, 8)
    return False, None


def comparisons(results, groups, reps=REPS):
    rng = np.random.default_rng(BOOTSTRAP)
    tests = {}
    for p in (PUSH, ROOM):
        criteria = [t for t in TESTS if t[0] == p]
        selected = results[p]["selected"]

        def diff(t, k):
            a = hits(selected, t).astype(int)
            b = hits(results[p][k], t).astype(int)
            return a - b

        differences = [diff(t, k) for _, t, k, _ in criteria]
        terms = np.stack([a.sum(1) for a in differences], 1)
        draws = clustered(terms, groups[p], rng, reps)
        for j, (panel, t, k, threshold) in enumerate(criteria):
            bounds = np.quantile(draws[:, j], [0.005, 0.995])
            ok, fallback = decision(differences[j], bounds[0], threshold, groups[p])
            tests[panel, t, k, threshold] = dict(
                panel=panel,
                limit=t,
                comparator=k,
                minimum=threshold,
                **pair(selected, results[p][k], t),
                adjusted_pp=bounds.round(7).tolist(),
                interval95_pp=np.quantile(draws[:, j], [0.025, 0.975]).round(7).tolist(),
                equal_cluster_upper_pp=fallback,
                passed=ok,
            )
    return [tests[t] for t in TESTS]


def summary(text, proof):
    data, key = lock()
    tables = decode(text)
    groups = {p: [r["family"] for r in cases(p)] for p in SIZES}
    experiments = comparisons(tables, groups)
    count = 0
    panels = {}
    for p in SIZES:
        results = {}
        for method, a in tables[p].items():
            for seed in FITS:
                series = proof[p + "_" + str(seed)]
                q = series[method]
                count += len(q["different"])
                check(
                    bool(q["different"]) == (q["through50"] != series["selected"]["through50"]),
                    "Prefix difference",
                )
            limits = (75, 90, LIMIT[p])
            results[method] = dict(
                **describe(a, LIMIT[p]),
                mean_by={
                    str(t): round(float(np.where(hits(a, t), a, t).mean()), 7) for t in limits
                },
            )
        panels[p] = dict(
            cases=SIZES[p],
            groups=len(set(groups[p])),
            table=results,
            paired={
                k: {
                    str(t): pair(tables[p]["selected"], tables[p][k], t)
                    for t in (50, 75, 90, LIMIT[p])
                }
                for k in ("unified", "short")
            },
        )
    return dict(
        registration=key,
        ledger=sha(text.encode()),
        trials=TOTAL,
        choice=data["choice"],
        panels=panels,
        prefix_differences=count,
        tests=experiments,
        all_requirements=all(t["passed"] for t in experiments[:3]),
    )


def main(raw, write):
    check(raw or not write, "Raw files required")
    text, proof = extract(raw) if raw else (LEDGER.read_text(), read(PREFIX))
    out = summary(text, proof)
    emit(LEDGER, text, write)
    emit(PREFIX, proof, write)
    emit(SUMMARY, out, write)
    print("Selected", out["choice"], "requirements", out["all_requirements"])
    for r in out["tests"]:
        print(r["panel"], r["limit"], r["comparator"], r["pp"], r["adjusted_pp"], r["passed"])
    print("Verified", out["trials"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
