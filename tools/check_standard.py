"""Recalculate scores from paired first-hit tables. Only the standard library is needed."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "standard"
TASKS = ("tworoom", "reacher", "cube", "pusht")
SEEDS = (0, 42, 3072)
METHODS = {
    "official": ("fiber", "intact", "lewm"),
    "native": ("fiber", "lewm"),
    "prospective": ("covered", "bridge", "covered_control"),
}
SIZES = {"official": 100, "native": 50, "prospective": 1607}
IDS = ["task", "eval_seed", "row", "episode", "start"]


def columns(method: str) -> list[str]:
    return ["lewm"] if method == "lewm" else [f"{method}_s{s}" for s in SEEDS]


def tasks(panel: str) -> tuple[str, ...]:
    return ("pusht",) if panel == "prospective" else TASKS


def draws(panel: str) -> tuple[int, ...]:
    return (0, 1, 42) if panel == "official" else (42,)


def load_table(folder: Path, panel: str):
    source = folder / f"{panel}.csv"
    fields = IDS + [col for method in METHODS[panel] for col in columns(method)]
    groups = defaultdict(list)
    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(f"Unknown columns in {source.name}")
        for raw in reader:
            if None in raw or None in raw.values():
                raise ValueError("Incomplete row")
            task = raw.pop("task")
            row = {k: int(v) for k, v in raw.items()}
            if min(row.values()) < 0 or any(row[c] > 50 for c in fields[len(IDS) :]):
                raise ValueError(f"Invalid first-hit step in {source.name}")
            groups[task, row["eval_seed"]].append(row)
    if set(groups) != {(t, ev) for t in tasks(panel) for ev in draws(panel)}:
        raise ValueError(f"Task or seed missing from {source.name}")
    for key, data in groups.items():
        rows = [r["row"] for r in data]
        if len(rows) != SIZES[panel] or rows != sorted(set(rows)):
            raise ValueError(f"Invalid row order, missing start or duplicate within {panel} {key}")
    return groups


def stats(rows, method):
    names = columns(method)
    hits = [row[c] for row in rows for c in names]
    return {
        "attempts": len(hits),
        "solved": sum(t > 0 for t in hits),
        "within_25": sum(0 < t <= 25 for t in hits),
        "by_model": {c: sum(r[c] > 0 for r in rows) for c in names},
        "all_models_solved": sum(all(r[c] > 0 for c in names) for r in rows),
        "mean_commands_failure_at_50": round(sum(t or 50 for t in hits) / len(hits), 6),
    }


def summarize(folder: Path = ROOT):
    panels = {}
    observed = set()
    for panel, methods in METHODS.items():
        grouped = load_table(folder, panel)
        table_path = folder / f"{panel}.csv"
        subsets = {}
        for task in tasks(panel):
            rows = [r for ev in draws(panel) for r in grouped[task, ev]]
            episodes = {r["episode"] for r in rows}
            if task == "pusht":
                if panel == "prospective":
                    if episodes & observed or len(episodes) != 1607:
                        raise ValueError("The prospective sample must use disjoint source episodes")
                else:
                    observed.update(episodes)
            subsets[task] = {
                "listed_starts": len(rows),
                "distinct_rows": len({r["row"] for r in rows}),
                "source_episodes": len(episodes),
                "methods": {method: stats(rows, method) for method in methods},
            }
        all_rows = [r for group in grouped.values() for r in group]
        panels[panel] = {
            "csv_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
            "tasks": subsets,
            "total": {method: stats(all_rows, method) for method in methods},
        }
    return panels


def check(folder: Path = ROOT) -> None:
    actual = summarize(folder)
    expected = json.loads((folder / "summary.json").read_text())
    if actual != expected:
        raise ValueError("First-hit tables and recorded aggregates disagree")
    for panel, entries in actual.items():
        for method, result in entries["total"].items():
            print(
                f"{panel:<12} {method:<17} {result['solved']:>4}/{result['attempts']:<4} "
                f"by 25 commands {result['within_25']}"
            )


if __name__ == "__main__":
    check()
