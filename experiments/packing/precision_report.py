"""Rebuild all paired final-placement contrasts after independent replay."""

from __future__ import annotations

import argparse

import numpy as np

from . import analysis as stats
from . import dense_report as base
from . import layouts
from . import precision as study
from . import protocol as p


def report(write=False):
    names = study.ARM_NAMES
    arms = {m: [] for m in names}
    stamps = {m: [] for m in names}
    result = dict(
        lock=study.verify(),
        cubes=study.N,
        cap=study.LIMIT,
        draws=stats.DRAWS,
        seed=stats.SEED,
        methods={},
        comparison={},
        primary=["graph", "raised", "precise"],
    )
    for family in layouts.FAMILIES:
        for block in range(10):
            group = []
            for arm in names:
                k = family, block, arm
                d, h = study.read(k)
                stamps[arm].append(base.check_replay(d, h, study.paths(*k), study.model_name(arm)))
                per = base.details(d, h, arm, family, study.N, block)
                for row, g, q in zip(per, d["goal"], d["request"], strict=True):
                    row.update(
                        max_change_mm=round(float(np.linalg.norm(g - q, axis=1).max()) * 100, 6)
                    )
                arms[arm].extend(per)
                group.append(d)
            for k in ("initial", "scoring", "goal", "seed"):
                for v in group[1:]:
                    np.testing.assert_array_equal(v[k], group[0][k])
            for v in group[2:]:
                np.testing.assert_array_equal(v["request"], group[1]["request"])
    for m, rows in arms.items():
        p.check(
            len(set(base.arr(rows, "start"))) == len(rows) == 400 and len(set(stamps[m])) == 40,
            "Invalid panel",
        )
        table = dict(
            total=base.summary(rows),
            by_family={
                f: base.summary([r for r in rows if r["family"] == f]) for f in layouts.FAMILIES
            },
            precise_pct=stats.uncertainty(base.arr(rows, "precise") * 100, 100),
            replay=stamps[m],
        )
        if table["total"]["precise"] == 400:
            table["perfect_lower"] = stats.ceiling(400)
        result["methods"][m] = table
        print(m, table["total"])
    for a, b in [
        ("graph", "raised"),
        ("graph", "inspect"),
        ("graph", "affine"),
        ("inspect", "raised"),
    ]:
        comp = base.compare(arms[a], arms[b])
        result["comparison"][a + "_minus_" + b] = comp
        print(a, b, comp["precise"])
    out = stats.reference.DIR
    stats.save(out / "precision_results.json", result, write)
    stats.save(out / "precision.csv", stats.csv_text([r for m in names for r in arms[m]]), write)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    report(a.write)
