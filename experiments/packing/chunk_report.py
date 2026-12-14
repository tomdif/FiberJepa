"""Verify query counts, execution, sparse proposals and paired eight-step comparisons."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import analysis as stats
from . import chunk, reference, trial
from . import chunk_study as study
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
            stamp = study.stamp(d, rec)
            p.check(json.loads(audit.read_text()) == stamp, "Missing physics replay")
            replays.append(p.digest(audit))
            if g == p.GROUPS[0] and m != "single":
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
                calls = count if m == "single" else int(d["queries"][j])
                width = 1 if m == "single" else chunk.SIZE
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
        and len(set(reconstructed)) == (0 if m == "single" else 5),
        "Incomplete validation",
    )
    return rows, replays, reconstructed


def totals(rows):
    out = stats.block(rows)
    for name in ("queries", "proposed", "unused", "half"):
        out[name] = sum(r[name] for r in rows)
    out.update(mean_queries=out["queries"] / len(rows), max_queries=max(r["queries"] for r in rows))
    return out


def diff(a, b):
    for k in ("start", "reset", "index", "task", "group"):
        p.check([r[k] for r in a] == [r[k] for r in b], "Unpaired contrast")
    out = stats.contrast(a, b)
    for name, scale in (("half", 100), ("queries", 1), ("misses", 1)):
        out[name] = stats.uncertainty(
            [scale * (x[name] - y[name]) for x, y in zip(a, b, strict=True)], 80
        )
    return out


def effect(data):
    def values(k):
        return np.array([r["commands"] for r in data[k]], float)

    # Mean across both inverse methods. A positive number denotes commands
    # saved by switching a specific part from gain to learned predictions.
    a, b, c, d = map(values, ("gain", "inverse", "forward", "fiber"))
    return {
        name: stats.uncertainty(x[80:], 80)
        for name, x in dict(
            forecast=(a - c + b - d) / 2,
            correction=(a - b + c - d) / 2,
            interaction=(b - d) - (a - c),
        ).items()
    }


def report(n, write=False):
    info = dict(
        lock=study.verify(),
        cubes=n,
        cap=p.CAP[n],
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        vs={},
        reference=reference.run()[str(n)]["file"],
    )
    all_rows = []
    grouped = {}
    for m in study.METHODS:
        rows, audit, other = batches(n, m)
        all_rows.extend(rows)
        grouped[m] = rows
        totals0 = totals(rows)
        info["models"][m] = dict(
            all=totals0,
            tasks2to5=totals(rows[80:]),
            by_task=[totals(rows[i : i + 80]) for i in range(0, 400, 80)],
            by_group=[totals([r for r in rows if r["group"] == g]) for g in p.GROUPS],
            weight=study.weight(m),
            replays=audit,
            reconstructed=other,
        )
        print(
            n,
            m,
            totals0["solved"],
            totals0["total_commands"],
            totals0["queries"],
            totals0["misses"],
            totals0["half"],
        )
        if m != "fiber":
            base = grouped["fiber"]
            info["vs"][m] = dict(all=diff(base, rows), tasks2to5=diff(base[80:], rows[80:]))
    info["effects_tasks2to5"] = effect(grouped)
    if n == 16:
        info["primary"] = info["vs"]["inverse"]["tasks2to5"]["saved"]
        print("Primary", info["primary"])
    base = reference.DIR / f"chunks{n}"
    stats.save(base.with_suffix(".csv"), stats.csv_text(all_rows), write)
    stats.save(base.with_suffix(".json"), info, write)
    return info


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("sizes", nargs="+", choices=study.SIZES, type=int)
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    for n in args.sizes:
        report(n, args.write)
