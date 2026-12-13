"""Check identical public task panels and compare local checkpoint runs."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from experiments.droid.analyze import check, quant, sha
from scripts.get_hweights import BEST

from .analysis import BOOTSTRAP, DRAWS, archive, as_csv, cost_report, paired
from .common import SEEDS, check_checkpoint, load

FOLDER = Path("benchmarks/hjepa")
TASKS = ("cube", "pusht", "ant", "fourroom")
FIBER = (0, 42, 3072)


def check_native(root, task, seed, reference, records):
    path = archive(root, "long-runs", f"native_h/{task}/fiber_s{seed}.json")
    data = load(path)
    check(data["task"] == task and data["n"] == len(records), "Task")
    for k in ("task_file_sha256", "budget", "policy", "batch", "offset", "commit", "successes"):
        check(data[k] == reference[k], k)
    for row, record in zip(data["outcomes"], records, strict=True):
        check(
            row["row"] == int(record["task_index"])
            and row["episode"] == int(record["source_episode"]),
            "Source",
        )
        check(
            row["start"] == int(record["start"]) and row["first_hit"] == int(record["first_hit"]),
            "Start or hit",
        )
        check(row["success"] == (row["first_hit"] > 0), "First hit")
        u = np.asarray(row["actions"], dtype="<f4")
        check(len(u) == (row["first_hit"] or data["budget"]) and np.isfinite(u).all(), "Actions")
        padded = np.pad(u, ((0, data["budget"] - len(u)), (0, 0)))
        check(
            hashlib.sha256(padded).hexdigest() == row["actions_sha256"] == record["actions_sha256"],
            "Action digest",
        )


def native(task, root):
    meta = load(FOLDER / "native.json")[task]
    with (FOLDER / "native.csv").open() as f:
        table = [x for x in csv.DictReader(f) if x["task"] == task]
    check(len(table) == 50 * len(FIBER) and len(meta) == len(FIBER), "Native panel")
    shared = {}
    arrays = []
    for seed in FIBER:
        m = meta[str(seed)]
        rec = [r for r in table if int(r["training_seed"]) == seed]
        check([int(r["task_index"]) for r in rec] == list(range(50)), "Grid")
        for k in ("source_episode", "start"):
            values = [int(r[k]) for r in rec]
            check(shared.setdefault(k, values) == values, k)
        for k in ("task_file_sha256", "budget", "commit"):
            check(shared.setdefault(k, m[k]) == m[k], k)
        hits = np.array([int(r["first_hit"]) for r in rec])
        check(((hits >= 0) & (hits <= m["budget"])).all(), "Native first hit")
        check((hits > 0).sum() == m["successes"], "Native total")
        check(np.where(hits > 0, hits, m["budget"]).mean() == m["mean_actions"], "Native cost")
        if root is not None:
            check_native(root, task, seed, m, rec)
        arrays.append(hits)
    audit = load(FOLDER / f"split_h_{task}.json")
    check(audit["matching_trained"] == 0 and audit["unique_tasks"] == 50, "Overlap")
    check(audit["unique_source_labels"] == len(set(shared["source_episode"])), "Sources")
    return shared, np.stack(arrays)


def read_solver(path):
    row = load(path)
    data = row.pop("rows")
    check(len(data) == 50 and [d["task"] for d in data] == list(range(50)), "Incomplete tasks")
    check(len(set(row.pop("chunk_sha256"))) == 50, "Duplicated chunk")
    for d in data:
        hit = d["first_hit"]
        check(d["success"] == (hit is not None), "Success mismatch")
        check(d["recorded_length"] > 0 and d["evaluation_time"] >= 0, "Missing observation")
        if d["success"]:
            check(d["wall_clock_to_success"] >= 0, "Missing timing")
        else:
            check(d["wall_clock_to_success"] is None, "Censored timing")
    row.update(
        first=[r["first_hit"] or 0 for r in data],
        lengths=[r["recorded_length"] for r in data],
        compute=cost_report([r["solves"] for r in data]),
        sha256=sha(path),
    )
    return quant(row)


def report(hits, seeds, budget):
    succeeds = hits > 0
    cost = np.where(succeeds, hits, budget)
    return dict(
        n=hits.size,
        solved=int(succeeds.sum()),
        distinct_solved_all=int(succeeds.all(0).sum()),
        successes_by_seed={str(s): int(k) for s, k in zip(seeds, succeeds.sum(1), strict=True)},
        mean_commands_capped=float(cost.mean()),
        median_first_success=float(np.median(hits[succeeds])) if succeeds.any() else None,
        by_cap={str(t): int((succeeds & (hits <= t)).sum()) for t in range(1, budget + 1)},
    )


def evaluate(runs, root, *, tasks=TASKS, families=None, archive_key="solver-simulator"):
    measures, table, keys = {}, [], set()
    for task in tasks:
        ticket, base = native(task, root)
        source = ticket["source_episode"]
        budget = ticket["budget"]
        hit = {"fiber": base}
        trained = {"fiber": FIBER}
        shared = {}
        for name in families or (BEST[task], "lewm"):
            seen = []
            for seed in SEEDS:
                path = f"references/{task}/{name}/seed{seed}.json"
                keys.add(path)
                if root is not None:
                    runs[path] = read_solver(root / path)
                r = runs[path]
                if archive_key is not None:
                    manifest = load(Path("benchmarks/artifacts") / (archive_key + ".json"))
                    check(
                        r["sha256"] == manifest["files"]["results/" + path]["sha256"],
                        "Solver archive",
                    )
                check_checkpoint(r["release"], task, name, seed)
                cfg = r["config"]
                ev = cfg["eval"]
                for k, v in (("eval", ev), ("world", cfg["world"]), ("length", r["lengths"])):
                    check(shared.setdefault(k, v) == v, f"Unequal {k}")
                check(r["task_sha256"] == ticket["task_file_sha256"], "Task mismatched")
                check(
                    ev["eval_budget"] == budget
                    and ev["num_eval"] == 50
                    and r["compute"]["cases"] == 50,
                    "Budget",
                )
                first = np.asarray(r["first"])
                check(
                    first.shape == (50,)
                    and first.dtype.kind == "i"
                    and ((first >= 0) & (first <= budget)).all(),
                    "Hits",
                )
                seen.append(first)
            hit[name] = np.stack(seen)
            trained[name] = SEEDS
        changes = {}
        for name, values in hit.items():
            if name == "fiber":
                continue
            d = 100 * ((base > 0).mean(0) - (values > 0).mean(0))
            cost = np.where(values, values, budget).mean(0) - np.where(base, base, budget).mean(0)
            changes[name] = dict(
                fiber_gain_pp=paired(d, source), commands_saved_capped=paired(cost, source)
            )
        for i in range(50):
            row = dict(
                task=task, case=i, source_episode=source[i], start=ticket["start"][i], budget=budget
            )
            for name, values in hit.items():
                method = "hjepa" if name == BEST[task] else name
                row[method + "_model"] = name
                for seed, a in zip(trained[name], values, strict=True):
                    row[f"{method}_{seed}"] = int(a[i]) or ""
            table.append(row)
        measures[task] = dict(
            budget=budget,
            distinct_sources=len(set(source)),
            methods={k: report(v, trained[k], budget) for k, v in hit.items()},
            comparisons=changes,
        )
        print(task, {k: v["solved"] for k, v in measures[task]["methods"].items()})
    check(keys == set(runs), "Unexpected cells")
    summary = dict(tasks=measures, draws=DRAWS, pcg64=BOOTSTRAP)
    return {
        "reference-runs.json": runs,
        "reference-first.csv": as_csv(table),
        "reference-summary.json": quant(summary),
    }
