"""Recalculate the separate, supervised goal-residual experiment from per-recording losses."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from . import (
    audit,
    bridge_data,
    bridge_eval,
    consolidation_lock,
    contrasts,
    tables,
)
from . import cue_probe as cp
from .download import digest
from .robot_data import ensure

ROOT = tables.FOLDER / "cue_probe"
CUES = {"written": slice(0, 1), "spoken": slice(1, 3), "translated": slice(3, 5)}


def registry(name):
    record = {}
    for arm in cp.ARMS:
        record[arm] = {str(s): cp.restore(name, arm, s)[1] for s in cp.SEEDS}
    rows = [entry for v in record.values() for entry in v.values()]
    ensure(
        len({r["count"] for r in rows}) == len({r["cache"] for r in rows}) == 1, "Unmatched probes"
    )
    ensure(len({r["digest"] for r in rows}) == len(rows), "Duplicate weights")
    return record


def freeze(write=False):
    records = dict(source=cp.version(), models={n: registry(n) for n in cp.PARENTS})
    return consolidation_lock.register(records, cp.LOCK, write)


def verify(rows, part):
    spec = audit.record(bridge_data.INDEX)[part]
    ensure(
        hashlib.sha256(b"".join(rows[k].tobytes() for k in bridge_eval.META)).hexdigest()
        == spec["keys"],
        "Different Bridge participants or gallery",
    )
    n = len(rows["label"])
    ensure(
        len(np.unique(rows["session"])) == spec["sessions"] and n == spec["videos"], "Wrong units"
    )
    ensure(rows["parent"].shape == (n,) and (rows["parent"] >= 0).all(), "Invalid parent")
    ensure(
        rows["familiar"].dtype == np.bool_ and (~rows["familiar"]).sum() == spec["new_text"],
        "Overlapping sentences",
    )
    return n


def validate(x, n):
    ensure(
        x.shape == (n, 2, len(cp.CUES), len(cp.STRENGTH))
        and (x >= 0).all()
        and np.isfinite(x).all(),
        "Invalid goals",
    )
    ensure((x[..., 0] == x[:, 0, 0, 0, None, None]).all(), "Null cue changes with speech")
    # Absolute error of a linear interpolation is convex in the interpolation weight.
    slope = np.diff(x, axis=-1) / np.diff(cp.STRENGTH)
    ensure((np.diff(slope, axis=-1) > -3e-5).all(), "Nonlinear cue interpolation")


def read(name, part, record):
    base = cp.RESULTS / name / part
    rows = audit.arrays(base / "rows.npz")
    n = verify(rows, part)
    data = {}
    for arm in cp.ARMS:
        for seed in cp.SEEDS:
            file = base / f"{arm}_{seed}.npz"
            expect = dict(
                probe=record[arm][str(seed)],
                part=part,
                errors=digest(file),
                rows=digest(base / "rows.npz"),
            )
            ensure(audit.record(file.with_suffix(".json")) == expect, "Changed scores")
            x = audit.arrays(file)["errors"]
            validate(x, n)
            data[(arm, seed)] = x
    return rows, data


def summarize(rows, data, part, name, *, draws=contrasts.DRAWS):
    familiar = rows["familiar"]
    table = []
    effects = {}
    for label, mask in [("novel", ~familiar), ("seen", familiar), ("all", np.ones_like(familiar))]:
        units = rows["session"][mask]
        parent = rows["parent"][mask]
        pairs = {}
        for (arm, seed), x in data.items():
            tag = arm + "_" + str(seed) + "_"
            error = x[mask]
            base = error[:, 0, 0, 0]
            pairs[tag + "base_vs_parent"] = contrasts.Pair(base, parent)
            if arm == "full":
                for control in ("forecast", "history"):
                    pairs[tag + "vs_" + control] = contrasts.Pair(
                        base, data[(control, seed)][mask, 0, 0, 0]
                    )
            for kind, idx in CUES.items():
                mean = error[:, :, idx].astype("f8").mean(2)
                for j, strength in enumerate(cp.STRENGTH[1:], start=1):
                    correct, wrong = mean[:, :, j].T
                    if kind == "spoken":
                        sign = tag + str(strength) + "_"
                        pairs[sign + "vs_none"] = contrasts.Pair(correct, base)
                        pairs[sign + "vs_wrong"] = contrasts.Pair(correct, wrong)
                    table.append(
                        dict(
                            model=name,
                            split=part,
                            subset=label,
                            recordings=len(base),
                            sessions=len(np.unique(units)),
                            arm=arm,
                            seed=seed,
                            modality=kind,
                            weight=strength,
                            parent=float(np.mean(parent, dtype="f8")),
                            passive=float(np.mean(base, dtype="f8")),
                            correct=correct.mean().item(),
                            wrong=wrong.mean().item(),
                        )
                    )
        effects[label] = contrasts.paired(pairs, units, draws=draws)
    return table, effects


def run(preview, write=False):
    audit.start()
    records = {cp.PILOT: registry(cp.PILOT)} if preview else freeze()["models"]
    for name, entries in records.items():
        for part in ("dev",) if preview else ("dev", "test"):
            rows, data = read(name, part, entries)
            table, est = summarize(rows, data, part, name)
            prefix = name + "_" + part
            tables.setfile(ROOT / (prefix + ".csv"), tables.csv_text(table), write)
            tables.setfile(ROOT / (prefix + ".json"), dict(weights=entries, paired=est), write)
            for row in table:
                if (
                    row["modality"] == "spoken"
                    and row["weight"] == 0.25
                    and row["subset"] == "novel"
                ):
                    print(
                        prefix,
                        row["arm"],
                        row["seed"],
                        *(round(row[k], 7) for k in ("parent", "passive", "correct", "wrong")),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.freeze:
        audit.start()
        freeze(args.write)
    else:
        run(args.preview, args.write)
