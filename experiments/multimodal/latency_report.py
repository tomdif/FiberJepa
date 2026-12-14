"""Read raw timing trials and align inputs and model identity across measurement hosts."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import audit, freeze
from . import latency as bench
from .download import digest
from .robot_data import ensure


def time_row(row, count, gpu):
    ensure(
        len(row["ns"]) == count and all(type(t) is int and t > 0 for t in row["ns"]), "Timing count"
    )
    audit.close(bench.moments(row["ns"]), row["ms"])
    b = row["added_bytes"]
    ensure((gpu and type(b) is int and b > 0) or (not gpu and b is None), "Allocation")
    ensure(len(row["sha256"]) == 64 and int(row["sha256"], 16) > 0, "Output hash")
    return row["ms"]


def check(doc, host, name, source):
    gpu = host != "apple"
    ensure(
        doc["device"] == ("cuda" if gpu else "cpu")
        and doc["host"] == host
        and bench.HARDWARE[host] in doc["hardware"],
        "Timing hardware",
    )
    ensure(
        not doc["smoke"]
        and doc["model"] == name
        and doc["sha256"] == source["model"]
        and doc["parameters"] == source["parameters"]
        and doc["parameter_bytes"] == doc["parameters"] * 4,
        "Weight identity or precision",
    )
    ensure(
        doc["code"] == digest(Path(bench.__file__))
        and doc["precision"] == "FP32"
        and doc["threads"] == 1,
        "Timing code",
    )
    ensure(
        doc["warm"] == bench.WARMUP
        and doc["trials"] == bench.TRIALS
        and doc["chunk"] == bench.CHUNK,
        "Timing protocol",
    )
    ensure(
        0 <= doc["reuse_error"] <= bench.TOL and list(doc["results"]) == list(bench.WORK),
        "Reuse or workload set",
    )
    ensure(("history" in doc) == (name == "unified_s0"), "Missing history run")
    ensure(
        len(doc["inputs"]) == 12 and all(len(v) == 64 for v in doc["inputs"].values()),
        "Benchmark input",
    )
    for row in doc["results"].values():
        time_row(row, bench.TRIALS, gpu)
        ensure(0 <= row["max_error"] <= bench.TOL, "Different outputs on repeated calls")
    if "history" in doc:
        ensure([v["length"] for v in doc["history"]] == list(bench.LENGTHS), "History schedule")
        for item in doc["history"]:
            ensure(0 <= item["max_difference"] <= bench.TOL, "Different stream prediction")
            for k in ("dense", "stream"):
                time_row(item[k], bench.CONTEXT_RUNS, gpu)


def table(hosts, models):
    sources = {}
    reference = None
    reference_history = None
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        (
            "host",
            "model",
            "parameters",
            "workload",
            "calls",
            "median_ms",
            "p95_ms",
            "mean_ms",
            "extra_torch_bytes",
            "maximum_absolute_difference",
            "file",
        )
    )

    def emit(k, v, error):
        writer.writerow(
            (
                host,
                name,
                d["parameters"],
                k,
                len(v["ns"]),
                *[f"{v['ms'][j]:.6f}" for j in ("median", "p95", "mean")],
                v["added_bytes"],
                f"{error:.9g}",
                str(file.relative_to(bench.FOLDER)),
            )
        )

    for name in models:
        source = freeze.lookup(name)
        for host in hosts:
            file = bench.FOLDER / host / (name + ".json")
            d = audit.record(file)
            check(d, host, name, source)
            if reference is None:
                reference = d["inputs"]
            ensure(reference == d["inputs"], "Different timing inputs")
            for k, v in d["results"].items():
                err = max(v["max_error"], d["reuse_error"] if k in ("reuse64", "reencode64") else 0)
                emit(k, v, err)
            if "history" in d:
                keys = [row["input"] for row in d["history"]]
                if reference_history is None:
                    reference_history = keys
                ensure(keys == reference_history, "Different timeline")
                for item in d["history"]:
                    for k in ("dense", "stream"):
                        emit(k + str(item["length"]), item[k], item["max_difference"])
            sources[name, host] = d
    return buf.getvalue(), sources


def run(write):
    text, sources = table(bench.HARDWARE, bench.MODELS)
    file = bench.FOLDER / "calls.csv"
    if write:
        file.write_text(text)
    ensure(file.read_text() == text, "Changed timing report")
    for host in bench.HARDWARE:
        r = sources["unified_s0", host]["results"]
        median = {k: v["ms"]["median"] for k, v in r.items()}
        ratio = median["reencode64"] / median["reuse64"]
        ensure(np.isfinite(ratio) and ratio > 0, "Relative speed")
        print(host, {k: round(v, 3) for k, v in median.items()}, "Reuse factor", round(ratio, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
