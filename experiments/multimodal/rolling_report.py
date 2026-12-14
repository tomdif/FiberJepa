"""Verify real-stream equivalence against the earlier encoder and CPU moving-window timings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import audit, latency, tables
from . import rolling_check as live
from . import rolling_cost as cost
from .download import digest
from .robot_data import ensure


def verify(device):
    path = live.DEST / ("legacy_" + device + ".json")
    first = audit.record(path)
    now = audit.record(live.DEST / (device + ".json"))
    ensure(now["prior"] == digest(path), "Prior run")
    ensure(
        now["code"] == digest(Path(live.__file__))
        and now["weights"] == tables.identity(tables.BASE)
        and now["tolerance"] == live.TOL,
        "Different rolling check",
    )
    ensure(
        all(now[k] == first[k] for k in ("weights", "device", "code", "tolerance", "torch"))
        and list(now["sources"]) == list(first["sources"]) == list(live.NAMES),
        "Different model or input",
    )
    counts = dict.fromkeys(("rows", "questions", "media_dense", "media_cached"), 0)
    errors = []
    for k, record in now["sources"].items():
        old = first["sources"][k]
        ensure(
            {i: v for i, v in record.items() if i not in ("steps", "media_cached")} == old,
            "Changed full-window output",
        )
        ensure(
            len(record["dense"]) == 64
            and record["source"] == audit.pack_hash(k, "dev")
            and len(set(record["starts"])) == live.BATCH
            and record["rows"] == live.BATCH * live.COUNT
            and record["history"] == live.streams.lookback(k) + 1,
            "Source coverage",
        )
        ensure(
            record["media_dense"] * (live.COUNT + 1) == record["media_cached"] * live.COUNT * 2,
            "Feature count",
        )
        ensure(
            list(record["steps"]) == [str(t) for t in range(0, live.TOTAL + 1, live.SHIFT)],
            "Missing steps",
        )
        for i in counts:
            counts[i] += record[i]
        for row in record["steps"].values():
            ensure(row["tensor_bytes"] > 0, "Storage")
            errors.extend(row[i] for i in ("memory_error", "latent", "numeric"))
    ensure(np.isfinite(errors).all() and min(errors) >= 0 and max(errors) <= live.TOL, "Mismatch")
    print(device, counts, "max error", max(errors))
    return first["sources"]


def costs(host):
    doc = audit.record(live.DEST / ("cost_" + host + ".json"))
    ensure(
        latency.HARDWARE[host] in doc["device"]
        and doc["code"] == digest(Path(cost.__file__))
        and doc["weights"] == tables.identity(tables.BASE)
        and doc["threads"] == 1
        and doc["trials"] == cost.STEPS
        and doc["warm"] == cost.WARM,
        "Timing setup",
    )
    for item, width in zip(doc["results"], cost.WIDTHS, strict=True):
        ensure(
            item["width"] == width
            and item["tensor_bytes"] == 36_992 * width
            and 0 <= item["max_abs"] <= live.TOL,
            "Cache size or error",
        )
        for k in ("dense", "cached"):
            values = item["timings"][k]
            ensure(
                len(values["ns"]) == cost.STEPS
                and all(type(n) is int and n > 0 for n in values["ns"]),
                "Time samples",
            )
            audit.close(latency.moments(values["ns"]), values["ms"])
        print(
            host,
            width,
            *[round(item["timings"][k]["ms"]["median"], 3) for k in ("dense", "cached")],
        )


def main():
    sources = verify("cpu")
    second = verify("cuda")
    for name, one in sources.items():
        ensure(all(one[k] == second[name][k] for k in one if k != "dense"), "Different episodes")
    costs("apple")


if __name__ == "__main__":
    main()
