"""Reconstruct counts, movements and paired temporary placement comparisons."""

from __future__ import annotations

import argparse

import numpy as np

from . import analysis as stats
from . import dense_report as base
from . import (
    layouts,
    trial,
)
from . import parking_study as study
from . import protocol as p


def counts(moves):
    park = moves[:, 2] == 1
    high = park & (moves[:, -1] > 0.04)
    return dict(
        moves=len(moves),
        temporary=int(park.sum()),
        elevated=int(high.sum()),
        used=int(park.any()),
        stacked=int(high.any()),
    )


def totals(rows):
    d = base.summary(rows)
    d.update(
        {
            k: int(base.arr(rows, k).sum())
            for k in ("moves", "temporary", "elevated", "used", "stacked")
        }
    )
    if d["precise"] == len(rows):
        d["strict_lower"] = stats.ceiling(len(rows))
    return d


def restrict(rows, family):
    return [r for r in rows if r["family"] == family]


def report(write=False):
    arms = {k: [] for k in study.MODES}
    stamps = {k: [] for k in arms}
    result = dict(
        lock=study.verify(),
        cubes=study.N,
        cap=study.precision.LIMIT,
        draws=stats.DRAWS,
        seed=stats.SEED,
        methods={},
        comparison={},
    )
    for family in layouts.FAMILIES:
        for block in range(10):
            group = []
            for arm, (model, how) in study.MODES.items():
                k = family, block, arm
                d, receipt = study.read(k)
                stamps[arm].append(base.check_replay(d, receipt, study.paths(*k), model))
                rows = base.details(d, receipt, arm, family, study.N, block)
                for row, m in zip(rows, trial.split_arrays(d, "moves", "count"), strict=True):
                    row.update(counts(m))
                    if how != "shelf":
                        p.check(not row["elevated"], "Unexpected platform")
                arms[arm].extend(rows)
                group.append(d)
            for k in ("initial", "scoring", "goal", "request", "seed"):
                for v in group[1:]:
                    np.testing.assert_array_equal(v[k], group[0][k])
    for m, rows in arms.items():
        p.check(
            len(set(base.arr(rows, "start"))) == len(rows) == 400 and len(set(stamps[m])) == 40,
            "Incomplete panel",
        )
        result["methods"][m] = dict(
            total=totals(rows),
            by_family={f: totals(restrict(rows, f)) for f in layouts.FAMILIES},
            replay=stamps[m],
        )
        print(m, result["methods"][m]["total"])
    for a, b in [("graph", "shelf"), ("graph", "rim"), ("rim", "shelf"), ("affine", "shelf")]:
        x, y = arms[a], arms[b]
        result["comparison"][a + "_minus_" + b] = dict(
            all=base.compare(x, y),
            **{f: base.compare(restrict(x, f), restrict(y, f)) for f in layouts.FAMILIES},
        )
    q = result["comparison"]["graph_minus_shelf"]["permutation"]
    result["primary"] = dict(saved=q["commands"], no_fewer_strict=q["precise"]["mean"] <= 0)
    print("Primary", result["primary"])
    out = stats.reference.DIR
    stats.save(out / "parking_results.json", result, write)
    stats.save(
        out / "parking.csv", stats.csv_text([r for rows in arms.values() for r in rows]), write
    )
    return result


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
