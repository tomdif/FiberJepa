"""Regrade every sparse-feedback trajectory and the four planned paired contrasts."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import deadline_report as earlier
from .choose_interval import FOLDER, parse
from .deadline_report import COLUMNS, IDENTITY
from .exploration import trial
from .horizon_report import KEYS, TASKS, reference
from .interval_lock import (
    ARMS,
    OUT,
    PUBLIC,
    RANDOM,
    REGRESSION,
    REPS,
    TESTS,
    TOTAL,
    config,
    grid,
    lock,
    relative,
)
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import STEPS, receipt
from .transfer_draw import BASE
from .transfer_report import clustered, describe, hits, pair
from .windows import SIZES, cases

LEDGER = FOLDER / "outcomes.csv"
HORIZON = FOLDER / "public.csv"
SUMMARY = FOLDER / "summary.json"
LABELS = (*KEYS, *(f"{k}_{s}" for k in PUBLIC for s in FITS))
ALPHA = 0.05 / len(TESTS)


def extract(raw):
    data, key = lock()
    manifest = inventory("unified-sparse")
    visited = set()

    def records(p, s, k):
        path = raw / relative(p, s, k)
        proof = path.with_suffix(".verified.json")
        for f in (path, proof):
            name = str(OUT / f.relative_to(raw))
            check(sha(f.read_bytes()) == manifest[name]["sha256"], "Release hash")
            visited.add(name)
        obj = read(path)
        cfg = config(data, key, p, s, k)
        rows = obj["records"]
        check(obj["config"] == cfg, "Controller inputs")
        check(read(proof) == receipt(path, key, rows), "Replay")
        return rows

    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(COLUMNS)
    for p, s, k in grid():
        for r, c in zip(records(p, s, k), cases(p), strict=True):
            check(all(c[x] == r[x] for x in ("episode", "start", "row")), "Reserve task")
            w.writerow([p, k, s, *(c[x] for x in IDENTITY), trial(r, 2, STEPS[p])])

    public = io.StringIO()
    w = csv.writer(public, lineterminator="\n")
    w.writerow(LABELS)
    panel = reference()
    for p, s, k in grid(True):
        offset, budget = TASKS[p]
        subset = [r for r in panel if r["task"] == p]
        for i, (r, c) in enumerate(zip(records(p, s, k), subset, strict=True)):
            check(
                r["episode"] == int(c["source_episode"])
                and r["start"] == int(c["start"])
                and int(c["case"]) == i
                and r["row"] == i * (offset + 1),
                "Public task",
            )
            c[f"{k}_{s}"] = trial(r, 5 if p == "cube" else 2, budget)
    for c in panel:
        w.writerow([c[k] for k in LABELS])
    check(visited == set(manifest) and len(visited) == 84, "Complete release")
    return text.getvalue(), public.getvalue()


def regressions(text):
    public = csv.DictReader(io.StringIO(text))
    check(tuple(public.fieldnames) == LABELS, "Columns")
    original = csv.DictReader((BASE / "public-horizon.csv").read_text().splitlines())
    groups = {p: [] for p in TASKS}
    for r, c, t in zip(public, reference(), original, strict=True):
        check(all(r[x] == c[x] == t[x] for x in KEYS), "Public identities")
        groups[r["task"]].append({**r, **c, **t})
    out = {}
    for p, rows in groups.items():
        seeds = {k: FITS for k in (*PUBLIC, "held_frame", "unified", "fiber")}
        seeds.update(hjepa=(42, 43, 44), lewm=(42, 43, 44))
        a = {
            k: np.array([[int(r[f"{k}_{s}"] or 0) for s in v] for r in rows])
            for k, v in seeds.items()
        }
        limit = TASKS[p][1]
        check(
            all(x.shape == (50, 3) and x.min() >= 0 and x.max() <= limit for x in a.values()),
            "Range",
        )
        out[p] = dict(
            methods={k: describe(x, limit) for k, x in a.items()},
            paired={
                k: pair(a["selected"], a[k], limit) for k in ("other", "held_frame", "unified")
            },
        )
    return out


def criterion(change, lower, threshold, family):
    if change.any():
        return bool(lower > threshold), None
    sizes = np.unique(family, return_counts=True)[1]
    if threshold >= 0 or min(sizes) != max(sizes):
        return False, None
    upper = 100 * (1 - ALPHA ** (1 / len(sizes)))
    return bool(upper < -threshold), round(upper, 8)


def comparisons(tables, groups, reps=REPS):
    rng = np.random.default_rng(RANDOM)
    tests = []
    for p, k, minimum in TESTS:
        a, b = tables[p]["selected"], tables[p][k]
        limit = STEPS[p]
        d = hits(a, limit).astype(int) - hits(b, limit).astype(int)
        sample = clustered(d.sum(1, keepdims=True), groups[p], rng, reps)[:, 0]
        bounds = np.quantile(sample, [ALPHA / 2, 1 - ALPHA / 2])
        passed, upper = criterion(d, bounds[0], minimum, groups[p])
        tests.append(
            dict(
                panel=p,
                budget=limit,
                comparator=k,
                minimum=minimum,
                **pair(a, b, limit),
                adjusted_pp=bounds.round(7).tolist(),
                interval95_pp=np.quantile(sample, [0.025, 0.975]).round(7).tolist(),
                equal_cluster_upper_pp=upper,
                passed=passed,
            )
        )
    return tests


def report(text, public):
    data, key = lock()
    tables = parse(text, ARMS, cases, TOTAL)
    groups = {p: [r["family"] for r in cases(p)] for p in SIZES}
    prior = earlier.decode(earlier.LEDGER.read_text())
    tests = comparisons(tables, groups)
    panels = {}
    for p, m in tables.items():
        budget = STEPS[p]
        baseline = prior[p]["unified"]
        expected = np.where(baseline <= budget, baseline, 0)
        limits = sorted({25, 50, 75, 90, budget})
        panels[p] = dict(
            groups=len(set(groups[p])),
            cases=SIZES[p],
            changed_five_command_hits=np.argwhere(m["regular"] != expected).tolist(),
            methods={k: describe(x, budget) for k, x in m.items()},
            against={k: {str(t): pair(m["selected"], m[k], t) for t in limits} for k in ARMS[1:]},
        )
    return dict(
        registration=key,
        selection=data["methods"],
        trials=TOTAL,
        public_trials=REGRESSION,
        ledger=sha(text.encode()),
        familiar=sha(public.encode()),
        tests=tests,
        panels=panels,
        public=regressions(public),
        recovered=tests[0]["passed"],
        meets_tolerances=all(t["passed"] for t in tests[1:3]),
        memory_supported=tests[3]["passed"],
    )


def main(raw, write):
    check(raw or not write, "Require raw files")
    text, public = extract(raw) if raw else (LEDGER.read_text(), HORIZON.read_text())
    out = report(text, public)
    emit(LEDGER, text, write)
    emit(HORIZON, public, write)
    emit(SUMMARY, out, write)
    for t in out["tests"]:
        print(t["panel"], t["comparator"], t["pp"], t["adjusted_pp"], t["passed"])
    for k in ("panels", "public"):
        for p, row in out[k].items():
            print(p, {a: d["solved"] for a, d in row["methods"].items()})
    print("Checked", TOTAL + REGRESSION, "attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    main(**vars(parser.parse_args()))
