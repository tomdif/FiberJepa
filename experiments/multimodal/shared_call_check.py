"""Check complete mask and real-source coverage without the original recordings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import audit, bridge_data, object_probe, spoken_data
from . import shared_call as sc
from .download import digest
from .robot_data import ensure

FOLDER = audit.PAPER / "shared_call"
CALLS = dict(encoder=1, decoder=1)


def difference(d):
    ensure(
        set(d) == {"latent", "values"}
        and all(isinstance(v, (float, int)) and 0 <= v <= sc.TOL for v in d.values()),
        "Inconsistent forecasts",
    )
    return max(d.values())


def coverage(record):
    ensure(
        record["streams"] == list(sc.STREAMS)
        and record["requests"] == [list(q) for q in sc.ASK]
        and record["seed"] == sc.SEED,
        "Schema",
    )
    ensure(
        record["batch_size"] == sc.ALL == 127
        and record["queries"] == sc.ALL * len(sc.ASK)
        and record["calls"] == CALLS,
        "Split forward pass",
    )
    rows = record["rows"]
    keys = {"alone", "reverse", "absent", "stream", "suffix", "now"}
    ensure(
        [r["mask"] for r in rows] == list(range(1, sc.ALL + 1))
        and all(set(r) == keys | {"mask"} for r in rows),
        "Incomplete coverage",
    )
    worst = {k: max(difference(row[k]) for row in rows) for k in keys}
    ensure(worst == record["worst"], "Wrong maximum")
    return worst


def real(record, joint):
    old = audit.record(audit.PAPER / "mixed/unified_s0/cpu.json")
    rows = record["results"]
    prior = old["inputs"].copy()
    n = 32
    total = audit.record(spoken_data.INDEX)["splits"]["dev"]["recordings"]
    prior["spoken"] = dict(
        sha256=digest(spoken_data.INDEX), rows=np.linspace(0, total - 1, n, dtype=int).tolist()
    )
    if joint:
        total = audit.record(bridge_data.INDEX)["dev"]["videos"]
        prior["bridge"] = dict(
            sha256=digest(bridge_data.INDEX), rows=np.linspace(0, total - 1, n, dtype=int).tolist()
        )
    ensure(prior == record["inputs"] and len(prior) == 12 + int(joint), "Different cases")
    ensure(
        record["batches"] == len(rows) == n and record["rows"] == n * len(prior), "Source coverage"
    )
    largest = 0
    queries = 0
    for i, b in enumerate(rows):
        checks = b["checks"]
        ensure(set(checks) == set(prior) and b["calls"] == CALLS, "Missing prediction")
        for key, m in checks.items():
            if key == "spoken":
                target = sc.spoken.MODALITIES[i % 3]
                sensors = [k for k in sc.spoken.MODALITIES if k != target]
                requests = [[target, 0]]
            elif key == "bridge":
                sensors = ["state", "rgb", "wrist"]
                requests = [["state", 8], ["rgb", 8], ["audio", 0], ["text", 0]]
            else:
                sensors = old["outputs"][key]["sensors"]
                requests = old["outputs"][key]["queries"]
            ensure(
                set(sensors) == set(m["sensors"]) and requests == m["requests"],
                "Replaced measurement",
            )
            largest = max(largest, difference(dict(latent=m["latent"], values=m["values"])))
            queries += len(requests)
    ensure(record["worst"] == largest and record["queries"] == queries, "Data summary")
    return largest


def check(name):
    joint = name == "fiber13_s0"
    fingerprint = object_probe.identity(name, "dev")
    for device in ("cpu", "cuda"):
        r = audit.record(FOLDER / name / (device + ".json"))
        ensure(
            r["model"] == fingerprint and r["count"] == (4998714 if joint else 4436016),
            "Checkpoint ID",
        )
        ensure(r["script"] == digest(Path(sc.__file__)) and r["tolerance"] == sc.TOL, "Script ID")
        ensure((r["device"] == "cpu") == (device == "cpu"), "Execution device")
        print(name, device, coverage(r["subsets"]))
        if device == "cuda":
            print(name, "development", r["real"]["queries"], real(r["real"], joint))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("shared12_s0", "fiber13_s0"))
    check(p.parse_args().name)
