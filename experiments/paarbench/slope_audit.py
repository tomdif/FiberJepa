"""Check the Slope calibration records, release lineage and row-isolation controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("benchmarks/paarbench/calibration")
TASKS = ("pushobj_shape_shift", "pusht_visual_shift")


def read(path):
    row = json.loads(path.read_text())
    # Reject nonfinite values even in a column that isn't aggregated.
    json.dumps(row, allow_nan=False)
    return row


def require(condition, label):
    if not condition:
        raise ValueError(label)


def weights_for(code, train, files):
    expected = {
        f"models/paar-charts/chart_{code}.pt": train["chart"],
        f"models/paar-delta/delta_{code}.pt": train["initial"],
    }
    for tag, w in (("continued", 0.0), ("slope", 0.7)):
        fit = train["fits"][tag]
        require(fit["weight"] == w, tag)
        expected[f"models/paar-slope/{tag}_{code}.pt"] = fit["sha256"]
        history = fit["history"]
        require([t["epoch"] for t in history] == list(range(1, 25)), "epochs")
        for t in history:
            val = t["validation"]
            require(len(t["train"]) == 5 and list(val) == train["columns"], "metrics")
            require(
                all(x >= 0 for x in t["train"] + list(val.values()))
                and val["wrong"] <= val["shortfall"] <= 1,
                "metric range",
            )
    for path, digest in expected.items():
        require(files[path]["sha256"] == digest, path)
    return expected


def check(task, files, folder=ROOT):
    train = read(folder / f"{task}-slope-training.json")
    require(train["task"] == task and train["seed"] == 43502971 and not train["preview"], task)
    require(
        (train["train"], train["validation"], train["intervals"], train["eligible"])
        == (7273, 824, 109095, 102486),
        "windows",
    )
    require(sum(c[0] for c in train["curve"]) == 5 * train["train"] - 25, "curve support")
    # The omitted 25 have displacement outside retained bins.
    expected = weights_for(train["encoder"][:16], train, files)
    for mode, n in (("pilot", 200), ("remaining", 624)):
        d = read(folder / f"{task}-slope-{mode}.json")
        require(
            (d["setting"], d["model"], d["mode"], d["n"], d["seed"])
            == (task, train["source"], mode, n, 115921),
            "probe source",
        )
        spec = {"delta_0.5", "continued_0.5", "slope_0.5"}
        if mode == "pilot":
            spec.update(("slope_1", "slope_0.25"))
        require(set(d["conditions"]) == spec, mode)
        for tag, v in d["conditions"].items():
            p, a = v["probe"], v["aligned"]
            require(p["n"] == n and 0 <= p["within20"] <= n and 0 <= a["opposed"] <= n, tag)
            require(len(p["position"]) == 3 and all(x >= 0 for x in p["position"]), tag)
            require(-1 <= a["mean"] <= 1 and -1 <= a["median"] <= 1, tag)
            for col in ("length_mae", "mse"):
                col_values = v["validation"][col]
                require(len(col_values) == 5 and all(x >= 0 for x in col_values), col)
        print(task, mode, n, {k: v["probe"]["within20"] for k, v in d["conditions"].items()})
    return expected


def isolated(rows):
    checks = {("pushobj", "slope"), ("pusht", "slope"), ("pushobj", "continued")}
    require(
        len(rows) == len(checks) and {(r["encoder"], r["objective"]) for r in rows} == checks,
        "coverage",
    )
    for r in rows:
        require(
            r["batch"] == 50 and r["max_cross_gradient"] == 0 and r["exact"] is True, "isolation"
        )
        require([k["count"] for k in r["records"]] == list(range(5, 36, 5)), "update count")
        for k in r["records"]:
            for col in ("gradient_peak", "neighbor_difference"):
                require(math.isfinite(k[col]) and k[col] > 0, col)


def run(weights=False):
    files = {}
    for suffix in ("charts", "deltas", "slopes"):
        files.update(read(Path(f"benchmarks/artifacts/paar-{suffix}.json"))["files"])
    expected = {}
    for task in TASKS:
        expected.update(check(task, files))
    require(set(expected) == set(files) and len(expected) == 8, "artifacts")
    isolated(read(ROOT / "slope-isolation.json"))
    if weights:
        from .package_slope import validate

        validate()
        for p, h in expected.items():
            require(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true")
    run(parser.parse_args().weights)
