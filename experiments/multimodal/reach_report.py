"""Check the replication against its prespecified starts, commands and replay receipts."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, contrasts, goal_report, practice_run, reach, streams, tables
from . import goal_run as gr
from .download import digest
from .robot_data import ensure

PRIMARY = "practice_slots_direct"
REFERENCE = "practice_replay_direct"


def starts():
    registration = audit.record(reach.REGISTRY)
    ensure(set(registration) == set(reach.TASKS), "Missing simulator")
    for task, cohorts in registration.items():
        pack = audit.record(streams.DATA / task / "index.json")
        excluded = {i for split in ("train", "dev", "test") for i in pack[split]["episodes"]}
        ensure(set(cohorts) == set(reach.COHORTS), "Missing cohort")
        for part, meta in cohorts.items():
            e = set(meta["episode"])
            ensure(len(e) == len(meta["episode"]) == reach.N and not excluded & e, part)
            excluded |= e
            ensure(len(set(meta["row"])) == len(meta["start"]) == reach.N, "Invalid rows")
    return registration


def read(name, method, task, cohort, trained, meta):
    path = reach.OUT / cohort / name / f"{task}_{method}.json"
    record = audit.record(path)
    proof = path.with_suffix(".verified.json")
    receipt = audit.record(proof)
    ensure(record["config"] == reach.config(name, task, method, cohort, trained), "Protocol")
    ensure(digest(path) == receipt["sha256"], "Different actions")
    data = record["records"]
    ensure(len(data) == reach.N, "Missing starts")
    for key in ("row", "episode", "start"):
        ensure([r[key] for r in data] == meta[key], "Different assignment")
    for row in data:
        actions = gr.actions(row, 5 if task == "cube" else 2)
        if method == "hold":
            ensure(not actions.any(), "Nonzero hold")
        if method == "constant":
            for i in range(0, len(actions), gr.STEP):
                ensure((actions[i : i + gr.STEP] == actions[i]).all(), "Wrong constant plan")
    first = np.asarray([r["first_hit"] for r in data])
    ensure((first > 0).sum() == receipt["success"], "Wrong replay total")
    return first, dict(**receipt, proof_sha256=digest(proof))


def summary(times, primary, draws=contrasts.DRAWS):
    tasks = reach.TASKS
    totals, comparisons = {}, {}
    for task in (*tasks, "pooled"):
        use = tasks if task == "pooled" else (task,)
        by = {k: np.concatenate([traces[j] for j in use]) for k, traces in times.items()}
        n = len(by[primary])
        reference = by[primary]
        paired = {}
        totals[task] = {}
        for key, first in by.items():
            ensure(len(first) == n, "Different starts")
            stats = dict(n=n, restricted_mean=float(np.where(first > 0, first, gr.BUDGET).mean()))
            for t in goal_report.POINTS:
                hit = (first > 0) & (first <= t)
                stats[str(t)] = int(hit.sum())
                if key != primary:
                    win = (reference > 0) & (reference <= t)
                    paired[f"vs_{key}_by_{t}"] = contrasts.Pair(win, hit, scale=100.0)
            totals[task][key] = stats
        group = np.repeat(np.arange(len(use)), n // len(use))
        comparisons[task] = contrasts.paired(paired, np.arange(n), strata=group, draws=draws)
    return dict(totals=totals, primary_minus_other_pp=comparisons)


def score(study, cohort, primary, reference, write=False):
    registry = starts()
    times, records, weights = {}, {}, {}
    for name, (trained, methods) in study.items():
        weights[name] = tables.identity(name)
        for method in methods:
            key = f"{name}_{method}"
            times[key], records[key] = {}, {}
            for task in reach.TASKS:
                first, info = read(name, method, task, cohort, trained, registry[task][cohort])
                times[key][task] = first
                records[key][task] = info
    result = dict(
        primary=primary,
        reference=reference,
        cohort=cohort,
        starts=digest(reach.REGISTRY),
        draws=contrasts.DRAWS,
        seed=contrasts.SEED,
        weights=weights,
        **summary(times, primary),
        receipts=records,
    )
    tables.setfile(goal_report.DEST / ("reach_" + cohort + ".json"), result, write)
    print(
        cohort,
        primary,
        "vs",
        reference,
        result["primary_minus_other_pp"]["pooled"]["vs_" + reference + "_by_50"],
    )
    for k, row in result["totals"]["pooled"].items():
        print(k, *(result["totals"][task][k]["50"] for task in reach.TASKS), row)


def confirm(write=False):
    study = {
        n: (bool(practice_run.extra(n).get("slot_differences")), controls)
        for n, controls in reach.CONFIRM.items()
    }
    score(study, "confirm", PRIMARY, REFERENCE, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    confirm(p.parse_args().write)
