"""Exploratory paired differences for assigning final images to paths."""

from __future__ import annotations

import argparse
import csv
import io

import numpy as np

from .one_report import HOME, PREDICT, REPORT, TASKS, VARIANTS, analyze_switch
from .transcript import check, emit, read, sha

EFFECTS = HOME / "effects.json"
REPS = 100_000
SEED = 28167403


def pair(primary, alternative, rng, reps):
    check(primary.shape == alternative.shape and primary.shape[1:] == (64, 4), "Episode blocks")
    units = 2 * (primary - alternative)
    delta = units.sum(-1).astype(np.int64)
    sums = np.zeros(reps, dtype=np.int64)
    for group in delta:
        w = np.bincount(group + 8, minlength=17) / 64
        sums += rng.multinomial(64, w, size=reps) @ np.arange(-8, 9)
    draws = sums * 50 / primary.size

    def interval(tail):
        return np.quantile(draws, [tail, 1 - tail], method="linear").round(6).tolist()

    return dict(
        episodes=delta.size,
        n=primary.size,
        more=int((units > 0).sum()),
        less=int((units < 0).sum()),
        credit=[float(primary.sum()), float(alternative.sum())],
        pp=round(100 * float((primary - alternative).mean()), 6),
        ci95=interval(0.025),
        adjusted=interval(0.0025),
    )


def effects(text, reps=REPS):
    report = read(REPORT)
    check(
        sha(text.encode()) == report["labels"] and analyze_switch(text) == report["switch"],
        "Assignment ledger",
    )
    records = list(csv.DictReader(io.StringIO(text)))
    values = {}
    for name in VARIANTS:
        rows = [r for r in records if r["fit"] == name and r["channel"] == "total"]
        values[name] = np.asarray([float(r["assignment"]) for r in rows]).reshape(len(TASKS), 64, 4)
        check(values[name].sum() == report["switch"][f"{name}/all/all/total"]["points"][2], "Total")
    rng = np.random.default_rng(SEED)
    comparisons = {}
    for v in VARIANTS[1:]:
        summary = {}
        for i, label in enumerate((*TASKS, "all")):
            mask = slice(None) if label == "all" else slice(i, i + 1)
            summary[label] = pair(values["paired"][mask], values[v][mask], rng, reps)
        comparisons[v] = summary
    return dict(
        ledger=report["labels"], exploratory=True, replicates=reps, seed=SEED, versus=comparisons
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    doc = effects(PREDICT.read_text())
    emit(EFFECTS, doc, p.parse_args().write)
    for method, data in doc["versus"].items():
        print(method, data["all"])
