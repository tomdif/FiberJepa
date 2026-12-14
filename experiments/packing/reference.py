"""Audit W0 release aggregates. No remote model calls or redistribution of upstream code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import protocol as p

DIR = Path("benchmarks/packing")
DEST = DIR / "reference.json"
LOGS = {
    2: "zeroshot_8c_on_cube_double_n2_8seed",
    4: "zeroshot_8c_on_cube_quadruple_n4_8seed",
    8: "cube_octuple_5m_8seed",
    12: "zeroshot_8c_on_cube_12_custom_8seed",
    16: "zeroshot_8c_on_cube_16_custom_8seed",
}


def totals(counts):
    counts = np.array(counts)
    p.check(counts.shape == (8, 5) and np.isin(counts, np.arange(11)).all(), "Invalid task counts")
    return dict(
        solved=int(counts.sum()),
        full=int(counts[:, 1:].sum()),
        per_task=counts.sum(0).tolist(),
        rate=float(counts.sum() / 400),
        rate_full=float(counts[:, 1:].sum() / 320),
        sd=round(float(counts.sum(1).std(ddof=1) / 50), 8),
    )


def extract(path, n):
    d = json.loads(path.read_text())
    protocol = d["protocol"]
    b = d["benchmark"]
    p.check(
        tuple(protocol["fixed_seeds"] + protocol["blind_seeds"]) == p.GROUPS
        and b["n_entities"] == n
        and b["horizon_steps"] == p.CAP[n],
        "Different reference design",
    )
    counts = []
    for g, line in zip(p.GROUPS, b["per_seed"], strict=True):
        solved = [line["per_task"][f"T{k}"] / 10 for k in range(1, 6)]
        p.check(
            g == line["seed"]
            and line["n_eps"] == 50
            and sum(solved) == line["n_solved"]
            and sum(solved) * 2 == line["sr_pct"],
            "Inconsistent upstream results",
        )
        counts.append(list(map(int, solved)))
    result = totals(counts)
    p.check(
        np.isclose(result["rate"] * 100, b["summary"]["all"]["sr_mean"])
        and abs(result["sd"] * 100 - b["summary"]["all"]["sr_std"]) < 0.006,
        "Reference mean or deviation",
    )
    return dict(file=path.name, sha256=p.digest(path), per_group=counts, **result)


def run(write=False, source=False):
    if write or source:
        data = dict(
            source="https://github.com/Skalvv12/w0/tree/" + p.REV + "/results",
            checkpoint="8 cubes, 5M steps",
            panels={
                str(n): extract(p.SOURCE / "results" / (name + ".json"), n)
                for n, name in LOGS.items()
            },
        )
        if write:
            DEST.write_text(json.dumps(data, indent=2) + "\n")
        p.check(json.loads(DEST.read_text()) == data, "Reference changed")
    data = json.loads(DEST.read_text())
    p.check(
        data["source"] == "https://github.com/Skalvv12/w0/tree/" + p.REV + "/results"
        and set(map(int, data["panels"])) == set(LOGS),
        "Wrong study",
    )
    for n, name in LOGS.items():
        row = data["panels"][str(n)]
        p.check(
            row["file"] == name + ".json"
            and all(row[k] == v for k, v in totals(row["per_group"]).items()),
            "Inconsistent table",
        )
    return data["panels"]


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    q.add_argument("--source", action="store_true")
    opts = q.parse_args()
    for n, row in run(opts.write, opts.source).items():
        print(n, row["solved"], row["full"], row["per_task"])
