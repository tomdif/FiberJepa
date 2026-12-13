"""Check four overlapping single-task PushT jobs against isolated reruns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.transfer.records import read, require, sha, write

from .common import validate_solve

OUTPUT = Path("benchmarks/hjepa/replay.json")
FOLDER = Path("results/hjepa/reference/pusht/lewm/seed44/chunks")
CASES = (36, 37, 38, 39)
TIMINGS = {"wall_clock", "wall_clock_per_env", "wall_clock_to_success", "evaluation_time"}


def without_times(row):
    if isinstance(row, dict):
        return {k: without_times(v) for k, v in row.items() if k not in TIMINGS}
    if isinstance(row, list):
        return list(map(without_times, row))
    return row


def collect(root):
    used = {}
    for i in range(50):
        path = FOLDER / f"tasks_{i:03d}-{i + 1:03d}.json"
        original = root / path
        replay = root / "checks/pusht44" / path
        if i not in CASES:
            require(sha(original) == sha(replay), "Changed a task outside the overlap")
            continue

        # Include exact successful numeric chunks, preserving their distinct clocks.
        def record(p):
            return dict(sha256=sha(p), content=p.read_text())

        used[str(i)] = dict(original=record(original), replay=record(replay))
    return used


def check(rows, normalized=None):
    import hashlib

    require(list(rows) == list(map(str, CASES)), "Wrong task selection")
    for case, pair in rows.items():
        parsed = []
        for kind in ("original", "replay"):
            item = pair[kind]
            data = json.loads(item["content"])
            require(
                hashlib.sha256(item["content"].encode()).hexdigest() == item["sha256"],
                "Chunk identity",
            )
            require(
                data["episode_successes"] == [True] and data["success_rate"] == 100.0,
                "Unexpected outcome",
            )
            require(len(data["steps_to_success"]) == 1, "Wrong chunk length")
            validate_solve(data["solve_records"])
            parsed.append(data)
        a, b = parsed
        require(pair["original"]["sha256"] != pair["replay"]["sha256"], "Expected separate logs")
        require(without_times(a) == without_times(b), "Outcome or solver changed")
        if normalized is not None:
            i = int(case)
            require(normalized["chunk_sha256"][i] == pair["original"]["sha256"], "Reference log")
            r = normalized["rows"][i]
            require(
                r["success"]
                and r["first_hit"] == a["steps_to_success"][0]
                and r["solves"] == a["solve_records"],
                "Published row",
            )
        print(case, a["steps_to_success"][0], len(a["solve_records"]), "matched")


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--experiment", type=Path)
    c.add_argument("--normalized", type=Path)
    c.add_argument("--out", type=Path)
    args = c.parse_args()
    rows = collect(args.experiment) if args.experiment else read(OUTPUT)
    check(rows, read(args.normalized) if args.normalized else None)
    if args.out:
        require(args.experiment, "Original and independent replay traces required")
        write(args.out, rows)
    else:
        require(rows == read(OUTPUT), "Changed audit")
