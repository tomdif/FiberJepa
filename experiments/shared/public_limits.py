"""How much does a change in the deadline affect the familiar public comparison?

This is a descriptive reanalysis. Resample complete source episodes together
within each task, including overlapping starts, all solvers and their repeats.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from .challenge import digest
from .horizon_report import KEYS, REF, TASKS, reference
from .transcript import DOCS, FITS, check, emit, read

HOME = DOCS / "turn_return"
DEST = HOME / "limits.json"
PUBLIC = HOME / "public.csv"
SOURCES = (PUBLIC, REF / "reference-first.csv", REF / "hwm/reference-first.csv")
SEEDS = (42, 43, 44)
SYSTEMS = {
    "rolling_final": FITS,
    "late_final": FITS,
    "both_final": FITS,
    "hjepa": SEEDS,
    "lewm": SEEDS,
}
DRAWS = 100000
RANDOM = 16255823


def compare(a, b):
    return dict(
        pp=round(100 * float(a[0] - b[0]), 6),
        ci95=np.quantile(100 * (a[1:] - b[1:]), [0.025, 0.975], method="linear").round(6).tolist(),
    )


def input_rows():
    rows = {p: [] for p in TASKS}
    same = list(csv.DictReader(PUBLIC.read_text().splitlines()))
    extra = iter(csv.DictReader(SOURCES[-1].read_text().splitlines()))
    for first, solver in zip(same, reference(), strict=True):
        task = first["task"]
        check(all(first[k] == solver[k] for k in KEYS), "Different case order")
        row = {**first, **solver}
        if task == "fourroom":
            other = next(extra)
            check(all(first[k] == other[k] for k in KEYS), "Different FourRoom")
            row.update(other)
        check(
            int(first["case"]) == len(rows[task]) and int(first["budget"]) == TASKS[task][1], "Task"
        )
        rows[task].append(row)
    check(next(extra, None) is None and all(len(q) == 50 for q in rows.values()), "Coverage")
    return rows


def episodes(rows):
    labels = [r["source_episode"] for r in rows]
    ids = [np.flatnonzero(np.asarray(labels) == v) for v in dict.fromkeys(labels)]
    check(np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(rows))), "Membership")
    return ids


def counts(values, by):
    return ((values > 0) & (values <= by)).sum(axis=1)


def case_bootstrap(values, units, draws):
    summed = np.array([values[idx].sum() for idx in units])
    sizes = np.array([3 * len(idx) for idx in units])
    return np.r_[summed.sum() / sizes.sum(), (draws @ summed) / (draws @ sizes)]


def distribution(values, budget):
    check(values.shape == (50, 3) and values.min() >= 0 and values.max() <= budget, "First hit")
    ok = values[values > 0]
    return dict(
        total=values.size,
        by_half=int(counts(values, budget // 2).sum()),
        by_limit=len(ok),
        by_run=counts(values.T, budget).tolist(),
        successful_range=[int(ok.min()), float(np.median(ok)), int(ok.max())],
        mean_with_cap=round(float(np.where(values > 0, values, budget).mean()), 6),
        first=np.bincount(values.ravel(), minlength=budget + 1).tolist(),
    )


def analyze(reps=DRAWS):
    rng = np.random.default_rng(RANDOM)
    totals = {k: 0 for k in SYSTEMS}
    record = {}
    pooled = {k: [] for k in SYSTEMS}
    for task, cases in input_rows().items():
        systems = dict(SYSTEMS)
        if task == "fourroom":
            systems["hwm_l3"] = SEEDS
        limit = TASKS[task][1]
        units = episodes(cases)
        n = len(units)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        matrix = {
            k: np.array([[int(r[f"{k}_{s}"] or 0) for s in seeds] for r in cases])
            for k, seeds in systems.items()
        }
        stats = {k: distribution(v, limit) for k, v in matrix.items()}
        for k in SYSTEMS:
            totals[k] += stats[k]["by_limit"]
        result = {}
        for by in (limit // 2, limit):
            sample = {k: case_bootstrap(counts(a, by), units, draws) for k, a in matrix.items()}
            result[str(by)] = {
                k: {
                    ref: compare(sample[k], sample[ref])
                    for ref in systems
                    if ref not in tuple(SYSTEMS)[:3]
                }
                for k in tuple(SYSTEMS)[:3]
            }
            if by == limit:
                for k in SYSTEMS:
                    pooled[k].append(sample[k])
        record[task] = dict(
            sources=n, cases=len(cases), budget=limit, methods=stats, comparisons=result
        )
    check(
        all(read(HOME / "public.json")["totals"][k] == v for k, v in totals.items()),
        "Different public aggregate",
    )
    average = {k: np.mean(v, axis=0) for k, v in pooled.items()}
    differences = {
        k: {peer: compare(average[k], average[peer]) for peer in ("hjepa", "lewm")}
        for k in tuple(SYSTEMS)[:3]
    }
    return dict(
        inputs={str(p): digest(p) for p in SOURCES},
        reps=reps,
        seed=RANDOM,
        tasks=record,
        totals=totals,
        overall=differences,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    result = analyze()
    emit(DEST, result, parser.parse_args().write)
    print(result["totals"], result["overall"])
    for task, t in result["tasks"].items():
        print(
            task, t["sources"], [(q, t["comparisons"][q]["both_final"]) for q in t["comparisons"]]
        )
