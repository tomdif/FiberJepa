"""Audit and summarize image-goal control trajectories without loading a simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import audit, contrasts, goal_plans, robot_data, streams, tables
from . import goal_run as gr
from .download import digest
from .robot_data import ensure

POINTS = (8, 15, 25, 50)
DEST = audit.PAPER / "goals"
TASKS = robot_data.DOMAINS


def evidence(name, split, task, method, sha, *, root=gr.DEST, extra=None):
    file = root / name / split / (task + "_" + method + ".json")
    proof = file.with_suffix(".verified.json")
    data = audit.record(file)
    receipt = audit.record(proof)
    ensure(receipt["sha256"] == digest(file), "Changed plan")
    expected = dict(
        weights=sha,
        name=name,
        task=task,
        method=method,
        split=split,
        source=audit.pack_hash(task, split),
        observations="current_and_goal_rgb",
        episodes=64,
        step=gr.STEP,
        offset=gr.OFFSET,
        budget=gr.BUDGET,
        seed=gr.BASE,
        solver=digest(Path(goal_plans.__file__)),
        run=digest(Path(gr.__file__)),
    )
    ensure(data["config"] == {**expected, **(extra or {})}, "Changed setup")
    ids = audit.record(streams.DATA / task / "index.json")[split]["episodes"]
    values = data["records"]
    ensure(len(values) == 64 and ids == [r["episode"] for r in values], "Episode selection")
    timing = np.array([r["first_hit"] for r in values])
    hits = {str(t): int(((timing > 0) & (timing <= t)).sum()) for t in POINTS}
    ensure(hits == receipt["hits"], "Incorrect totals")
    for r in values:
        commands = gr.actions(r, 5 if task == "cube" else 2)
        if method == "hold":
            ensure(not commands.any(), "Nonzero hold")
        if method == "constant":
            for i in range(0, len(commands), gr.STEP):
                ensure((commands[i : i + gr.STEP] == commands[i]).all(), "Changed mean control")
    return dict(
        images=[[r[k] for k in ("row", "episode", "start")] for r in values],
        first=timing.tolist(),
        verified=digest(proof),
        **receipt,
    )


def summarize(records, base, *, draws=contrasts.DRAWS):
    summary = {}
    delta = {}
    for task in (*TASKS, "pooled"):
        selected = TASKS if task == "pooled" else (task,)
        paired = {}
        timing = {}
        for method, cases in records.items():
            for k in selected:
                ensure(cases[k]["images"] == records[base][k]["images"], "Unmatched episode")
            timing[method] = np.concatenate([cases[k]["first"] for k in selected])
        group = np.repeat(np.arange(len(selected)), len(timing[base]) // len(selected))
        summary[task] = {}
        for method, first in timing.items():
            stats = {"n": len(first)}
            for t in POINTS:
                observed = (first > 0) & (first <= t)
                stats[str(t)] = int(observed.sum())
                if method != base:
                    reference = (timing[base] > 0) & (timing[base] <= t)
                    paired[f"{base}_vs_{method}_by_{t}"] = contrasts.Pair(
                        reference, observed, scale=100.0
                    )
            summary[task][method] = stats
        delta[task] = contrasts.paired(paired, np.arange(len(group)), strata=group, draws=draws)
    return summary, delta


def pilot(write=False):
    name = tables.BASE
    sha = tables.identity(name)
    records = {
        k: {task: evidence(name, "dev", task, k, sha) for task in TASKS} for k in goal_plans.METHODS
    }
    totals, comparisons = summarize(records, "cycle")
    result = dict(
        weights=sha,
        draws=contrasts.DRAWS,
        seed=contrasts.SEED,
        totals=totals,
        cycle_minus_other_pp=comparisons,
        records=records,
    )
    tables.setfile(DEST / "dev.json", result, write)
    print("Development", totals["pooled"])
    for method in ("inverse", "constant", "forward", "fixed_mean"):
        print(method, comparisons["pooled"]["cycle_vs_" + method + "_by_50"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    pilot(p.parse_args().write)
