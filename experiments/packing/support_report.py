"""Check original commands, outcomes and replay of the two tower comparisons."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import analysis as stats
from . import column_study, reference, support_study, trial
from . import protocol as p


def read(study, panel, block):
    batches = []
    stamps = []
    for arm in study.ARMS:
        key = (panel, block, arm)
        data, h = study.read(key)
        _, receipt, audit = study.paths(*key)
        p.check(h["weight"] == stats.weight("fiber"), "Arm mismatch")
        p.check(
            json.loads(audit.read_text()) == support_study.replay_key(data, receipt),
            "Unverified tape",
        )
        stamps.append(p.digest(audit))
        batches.append(data)
    support_study.paired(*batches)
    a, b = batches
    ta, tb = [trial.split_arrays(d, "actions", "length") for d in batches]
    starts = trial.identities(a)
    rows = []
    for j, (x, y) in enumerate(zip(ta, tb, strict=True)):
        row = dict(
            panel=panel,
            block=block,
            index=j,
            reset=int(a["seed"][j]),
            start=starts[j],
            offset_m=float(a["offset"][j]),
            changed=int(a["changed"][j]),
            identical=int(np.array_equal(x, y)),
        )
        for arm, d in zip(study.ARMS, [a, b], strict=True):
            row[arm + "_solved"] = int(d["solved"][j])
            row[arm + "_commands"] = int(d["length"][j])
        rows.append(row)
    return rows, stamps


def paired(rows, arms):
    n = len(rows)

    def column(k):
        return np.asarray([r[k] for r in rows], dtype=np.int64)

    x, y = [column(arm + "_solved") for arm in arms]
    a, b = [column(arm + "_commands") for arm in arms]
    different = column("changed")
    same = column("identical")
    p.check(
        np.all((different == 1) | (same == 1)),
        "Unchanged observations must produce identical actions",
    )
    p.check(not np.any((same == 1) & (x != y)), "Same tape changed outcome")
    return dict(
        starts=n,
        changed=int(different.sum()),
        identical=int(same.sum()),
        solved=[int(x.sum()), int(y.sum())],
        only_new=int((x > y).sum()),
        only_previous=int((x < y).sum()),
        neither=int(((x + y) == 0).sum()),
        commands=[int(a.sum()), int(b.sum())],
        total_saved=int((b - a).sum()),
        success_points=stats.uncertainty(100 * (x - y), n),
        saved=stats.uncertainty(b - a, n),
    )


def report(columns=False, write=False):
    tag, study = ("columns", column_study) if columns else ("supports", support_study)
    info = dict(
        arms=list(study.ARMS),
        design=study.verify(),
        seed=stats.SEED,
        draws=stats.DRAWS,
        weight=stats.weight("fiber"),
        results={},
        receipts=[],
    )
    all_rows = []
    for panel, blocks in study.BLOCKS.items():
        rows = []
        for block in range(blocks):
            batch, stamps = read(study, panel, block)
            rows.extend(batch)
            info["receipts"].extend(stamps)
        p.check(len(rows) == study.BATCH * blocks, "Missing trial")
        info["results"][panel] = paired(rows, study.ARMS)
        print(tag, panel, info["results"][panel])
        all_rows.extend(rows)
    for k in ("reset", "start"):
        p.check(len({r[k] for r in all_rows}) == len(all_rows), "Duplicate initialization")
    p.check(len(set(info["receipts"])) == 2 * sum(study.BLOCKS.values()), "Duplicate receipt")
    stats.save(reference.DIR / (tag + "_results.json"), info, write)
    stats.save(reference.DIR / (tag + ".csv"), stats.csv_text(all_rows), write)
    return info


if __name__ == "__main__":
    p0 = argparse.ArgumentParser(description=__doc__)
    p0.add_argument("--columns", action="store_true")
    p0.add_argument("--write", action="store_true")
    args = p0.parse_args()
    report(args.columns, args.write)
