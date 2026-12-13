"""Recompute timing quantiles and validate the replay order and command identity."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from experiments.transfer.records import read, require

from .host_timing import check
from .latency import ARMS, BATCHES, ROOT, summarize
from .native_timing import verify
from .timing_inputs import CASES, output

SIZE = {"legacy": 112869, "contour": 80741, "tempo": 938353}


def check_row(data, backend, batch, arm):
    index = read(Path("benchmarks/artifacts/tempo-latency.json"))["files"]
    streams = {str(i): index[str(output(i))]["sha256"] for i in CASES}
    require(data["streams"] == streams and data["policy"] == arm, "Input or method differs")
    require(data["seed"] == 0 and data["parameters"] == SIZE[arm], "Parameter count")
    require(
        data["backend"] == backend
        and data["batch"] == batch
        and data["graph"] == (backend == "cuda"),
        "Device setup",
    )
    require(
        data["threads"] == 2 and data["warmups"] == 2 and data["init_ms"] > 0, "Timing environment"
    )
    rows = data["episodes"]
    require(len(rows) == (120 if batch == 1 else 12), "Trial count")
    for i, row in enumerate(rows):
        require(
            row["start"] == (i // 3 if batch == 1 else 0) and row["pair"] == CASES[i % 3],
            "Start order",
        )
        require(
            row["fallback"] == 0 and re.fullmatch("[0-9a-f]{64}", row["action_digest"]),
            "Invalid episode",
        )
    require(summarize(rows) == data["summary"], "Changed timings")


def audit(backend="cpu", root=ROOT):
    for batch in BATCHES:
        for arm in ARMS:
            record = read(root / f"{backend}_{batch}_{arm}.json")
            check_row(record, backend, batch, arm)
            print(arm, batch, record["summary"]["median_ms"], record["summary"]["p95_ms"])
    if backend == "cpu":
        reference = read(root / "cpu_1_tempo.json")
        check(read(root / "host.json"), reference)
        verify(read(root / "native.json"), reference)
        omitted = None
        for kind in ("eager", "trace"):
            data = read(root / f"brake_{kind}.json")
            require(data["skip_braked"] and data["trace"] == (kind == "trace"), "Timing mode")
            verify(data, reference)
            totals = [r["omitted"] for r in data["episodes"]]
            require(all(type(n) is int and 0 <= n <= 25 for n in totals), "Skipped forecasts")
            require(omitted is None or totals == omitted, "Different braking decisions")
            omitted = totals
            print(kind, sum(totals), "braking frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--root", type=Path, default=ROOT)
    audit(**vars(cli.parse_args()))
