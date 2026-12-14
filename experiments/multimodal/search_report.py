"""Audit all recorded retrieval measurements without a GPU or gallery files."""

from __future__ import annotations

import statistics
from pathlib import Path

from fiberjepa import search

from . import audit, latency, tables
from . import search_check as measure
from .download import digest
from .robot_data import ensure


def validate(row, shape, gpu):
    ensure(
        row["shape"] == list(shape)
        and len(row["inputs"]) == 2
        and all(len(s) == 64 for s in row["inputs"]),
        "Mismatched gallery",
    )
    ensure(
        row["top_one_changes"] == row["rank_changes"] == row["membership_changes"] == 0
        and row["reference_indices"] == row["blocked_indices"]
        and 0 <= row["max_score_error"] < 1e-6,
        "Ranking mismatch",
    )
    for name in ("dense", "blocked"):
        info = row[name]
        ns = info["ns"]
        ensure(
            len(ns) == measure.TRIALS
            and all(type(i) is int and i > 0 for i in ns)
            and statistics.median(ns) / 1e6 == info["median_ms"],
            "Measurements",
        )
        ensure(
            info["increase_bytes"]
            == info["high_water_bytes"] - info["start_high_water_bytes"]
            >= 0,
            "RSS",
        )
        b = info["extra_device_bytes"]
        ensure((gpu and b > 0) or (not gpu and b is None), "Peak GPU memory")


def report():
    inputs = {}
    total = 0
    for name in (*latency.HARDWARE, "rtx_partial4096_dev", "rtx_shared12_s0_val"):
        host = name.split("_")[0]
        d = audit.record(measure.OUTPUT / (name + ".json"))
        ensure(
            latency.HARDWARE[host] in d["hardware"]
            and d["runner"] == digest(Path(measure.__file__))
            and d["search"] == digest(Path(search.__file__)),
            "Runner",
        )
        ensure(
            (d["rows"], d["tile"], d["top"], d["seed"], d["trials"])
            == (measure.ROWS, measure.TILE, measure.TOP, measure.SEED, measure.TRIALS),
            "Configuration",
        )
        if host == name:
            for n, row in zip(measure.SIZES, d["rows_synthetic"], strict=True):
                validate(row, (measure.QUERIES, n, measure.DIM), host != "apple")
                ensure(
                    n == row["n"] and row["inputs"] == inputs.setdefault(n, row["inputs"]),
                    "Different inputs across hosts",
                )
                total += measure.TOP * measure.QUERIES
        else:
            n, k = (1024, 5123) if d["split"] == "dev" else (5000, 25035)
            ensure(
                name == f"{host}_{d['model']}_{d['split']}"
                and tables.identity(d["model"]) == d["weight"],
                "Wrong model",
            )
            validate(d, (n, k, measure.DIM), True)
            total += n * measure.TOP
    print("Checked", total, "matching ranked positions")


if __name__ == "__main__":
    report()
