"""Verify every sparse trajectory and compare on identical simulator starts."""

from __future__ import annotations

import argparse
import csv
import json

from . import analysis as stats
from . import (
    chunk,
    reference,
    trial,
)
from . import chunk_report as other
from . import chunk_study as base
from . import kinetic_study as study
from . import protocol as p


def batches(n, m):
    rows = []
    replays = []
    reconstructed = []
    for t in range(1, 6):
        for g in p.GROUPS:
            key = m, n, g, t
            d, h = study.read(key)
            path, rec, audit = study.paths(*key)
            stamp = base.stamp(d, rec)
            p.check(json.loads(audit.read_text()) == stamp, "Missing physics replay")
            replays.append(p.digest(audit))
            if g == p.GROUPS[0]:
                r = path.with_suffix(".reconstructed")
                expected = dict(stamp, prediction=p.key(d["prediction"]), weight=study.weight(m))
                p.check(
                    json.loads(r.read_text()) == expected,
                    "Missing reconstruction from sparse inputs",
                )
                reconstructed.append(p.digest(r))
            moves = trial.split_arrays(d, "moves", "n_moves")
            for j in range(10):
                count = int(d["length"][j])
                solved = int(d["solved"][j])
                calls = int(d["queries"][j])
                width = chunk.SIZE
                rows.append(
                    dict(
                        method=m,
                        cubes=n,
                        task=t,
                        group=g,
                        index=j,
                        reset=int(d["seed"][j]),
                        start=h["starts"][j],
                        solved=solved,
                        commands=count,
                        queries=calls,
                        proposed=calls * width,
                        unused=calls * width - count,
                        half=int(solved and 2 * count <= p.CAP[n]),
                        misses=int(d["misses"][j]),
                        moves=len(moves[j]),
                        buffers=int(moves[j][:, 2].sum()),
                    )
                )
    p.check(
        len({r["start"] for r in rows}) == len(rows) == 400
        and len(set(replays)) == 40
        and len(set(reconstructed)) == 5,
        "Incomplete validation",
    )
    return rows, replays, reconstructed


def control_rows(n):
    source = reference.DIR / f"chunks{n}.csv"
    baseline = json.loads(source.with_suffix(".json").read_text())
    p.check(baseline["lock"] == base.verify() and baseline["cubes"] == n, "Reference")
    with source.open() as f:
        raw = list(csv.DictReader(f))
    data = {}
    for method in base.METHODS:
        rows = [
            {k: v if k in ("method", "start") else int(v) for k, v in r.items()}
            for r in raw
            if r["method"] == method
        ]
        p.check(
            len(rows) == 400 and other.totals(rows) == baseline["models"][method]["all"],
            "Different summary",
        )
        data[method] = rows
    return data, p.digest(source)


def report(n, write):
    spec = study.design()
    p.check(
        spec["parent"] == base.verify()
        and spec["sizes"] == list(study.SIZES)
        and spec["methods"] == list(study.METHODS)
        and spec["system"] == study.kinetic.SHA
        and all(p.digest(k) == v for k, v in spec["files"].items()),
        "Code",
    )
    for name, sha in spec["motor"].items():
        if study.file(name).exists():
            p.check(p.digest(study.file(name)) == sha, "Wrong weights")
    matched, sha = control_rows(n)
    info = dict(
        lock=p.digest(study.LOCK),
        cubes=n,
        cap=p.CAP[n],
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        vs={},
        controls=sha,
    )
    collected = []
    for m in study.METHODS:
        rows, replay, rebuilt = batches(n, m)
        matched[m] = rows
        collected.extend(rows)
        info["models"][m] = dict(
            all=other.totals(rows),
            tasks2to5=other.totals(rows[80:]),
            by_task=[other.totals(rows[i : i + 80]) for i in range(0, 400, 80)],
            replays=replay,
            reconstructed=rebuilt,
        )
        print(
            n,
            m,
            *(
                info["models"][m]["all"][k]
                for k in ("solved", "total_commands", "queries", "half", "misses")
            ),
        )
    for m, rows in matched.items():
        if m == "joint":
            continue
        joint = matched["joint"]
        comparison = dict(all=other.diff(joint, rows), tasks2to5=other.diff(joint[80:], rows[80:]))
        for data in comparison.values():
            data["only_joint"] = data.pop("only_fiber")
        info["vs"][m] = comparison
    if n == 16:
        ref = info["vs"]["numeric"]["tasks2to5"]
        info["primary"] = dict(
            saved=ref["saved"],
            passes=bool(ref["saved"]["ci95"][0] > 0 and ref["success_points"]["mean"] >= 0),
        )
        print(info["primary"])
    out = reference.DIR / f"kinetic{n}"
    stats.save(out.with_suffix(".csv"), stats.csv_text(collected), write)
    stats.save(out.with_suffix(".json"), info, write)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+", choices=study.SIZES)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for n in args.sizes:
        report(n, args.write)
