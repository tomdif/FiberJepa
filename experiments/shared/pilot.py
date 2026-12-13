"""Recount the pilot using one score per common schedule across all tasks."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .transcript import DOCS, ROOT, TASKS, check, combined, emit, inventory, packet, sha

GROUPS = (
    "separate",
    "specialist",
    "standard",
    "unprojected",
    "feedback",
    "receding",
    "short",
    "bare",
)
FLAGS = ("cold", "past")
BASE = Path("development")
FIELDS = ("history", "task", "row", "episode", "start", *GROUPS)
CSV = DOCS / "pilot.csv"
DETAIL = DOCS / "pilot.json"


def extract(root, manifest):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    ckpt = manifest["models/shared/plain_full_0.pt"]["sha256"]
    controls = {
        m["sha256"]
        for name in ("standard-models", "development-models")
        for m in inventory(name).values()
    }
    policies = {}
    for label in FLAGS:
        for task in TASKS:
            starts, grades = None, []
            for setting in GROUPS:
                cfg, rows = packet(BASE / setting / label / (task + ".json"), manifest, root)
                check(
                    cfg["task"] == task
                    and cfg["variant"] == setting
                    and cfg["history"] == (label == "past"),
                    "Group",
                )
                check(
                    cfg["n"] == 64
                    and cfg["batch"] == 8
                    and cfg["init"] == 867254
                    and cfg["seed"] == 42,
                    "Pilot draws",
                )
                baseline = setting in ("separate", "specialist")
                key = f"{setting}/{task}" if baseline else setting
                policy = cfg["policy"]
                check(
                    policies.setdefault(key, policy) == policy, "Different rule within comparison"
                )
                if baseline:
                    check(policy["ckpt"] in controls, "Unknown specialist")
                else:
                    check(
                        policy["ckpt"] == ckpt
                        and policy["seed"] == 0
                        and policy["updates"] == 24000,
                        "Pooled identity",
                    )
                    check(
                        policy["schedule"] == setting and policy["parameters"] == 2655791, "Method"
                    )
                ids = [x[:3] for x in rows]
                if starts is None:
                    starts = ids
                check(starts == ids, "Unpaired starts")
                grades.append([x[-1] for x in rows])
            for source, hits in zip(starts, np.asarray(grades).T, strict=True):
                writer.writerow([label, task, *source, *hits])
    return out.getvalue(), policies


def recount(compact):
    reader = csv.reader(io.StringIO(compact))
    check(tuple(next(reader)) == FIELDS, "Columns")
    starts = {}
    tables = {}
    for flag in FLAGS:
        values = {name: {} for name in GROUPS}
        for task in TASKS:
            rows = [next(reader) for _ in range(64)]
            check(all(tuple(r[:2]) == (flag, task) for r in rows), "Missing group")
            nums = np.array([r[2:] for r in rows], dtype=int)
            check(nums.shape == (64, 3 + len(GROUPS)), "Record width")
            ids = nums[:, :3].tolist()
            check(
                len(set(nums[:, 1])) == 64 and starts.setdefault(task, ids) == ids,
                "Repeating or unmatched sources",
            )
            for k, name in enumerate(GROUPS):
                values[name][task] = nums[:, 3 + k]
        tables[flag] = {name: combined(data) for name, data in values.items()}
    check(next(reader, None) is None, "Extra rows")
    return tables


def main(raw, write):
    check(not write or raw, "Build from original logs")
    inventory_data = inventory("shared-pilot")
    check(len(inventory_data) == 65, "Expected 64 logs and the fit")
    if raw:
        compact, methods = extract(raw, inventory_data)
    else:
        import json

        compact = CSV.read_text()
        methods = json.loads(DETAIL.read_bytes())["policies"]
    stats = recount(compact)
    result = dict(
        pooled_weights=inventory_data["models/shared/plain_full_0.pt"]["sha256"],
        trials=len(GROUPS) * 2 * 4 * 64,
        csv_sha256=sha(compact.encode()),
        policies=methods,
        scores=stats,
    )
    emit(CSV, compact, write)
    emit(DETAIL, result, write)
    for flag in FLAGS:
        for label, tab in stats[flag].items():
            all_tasks = tab["all"]
            print(
                flag,
                label,
                *(tab[t]["solved"] for t in TASKS),
                all_tasks["solved"],
                all_tasks["by"]["25"],
                round(all_tasks["capped"], 3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, nargs="?", const=ROOT)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
