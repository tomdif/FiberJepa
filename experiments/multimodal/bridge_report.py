"""Verify each demonstration, rebuild all rank scores and compare by recording session."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from . import (
    audit,
    bridge_data,
    consolidation_lock,
    contrasts,
    evidence,
    integration_lock,
    spoken_eval,
    spoken_report,
    tables,
)
from . import bridge_eval as ev
from .robot_data import ensure

PILOTS = (consolidation_lock.ORIGIN, *integration_lock.PILOTS)
DEST = tables.FOLDER / "grounding"
SLICES = ("all", "novel", "seen", "with_wrist", "no_wrist")


def validate(data, spec):
    """Tie gallery keys back to the conversion and check every possible rank triple."""
    n, m = spec["videos"], spec["sentences"]
    ensure(
        hashlib.sha256(b"".join(data[k].tobytes() for k in ev.META)).hexdigest() == spec["keys"],
        "Gallery membership changed",
    )
    label = data["label"]
    count = np.bincount(label)
    ensure(label.shape == (n,) and len(count) == m and count.min() >= 1, "Label index")
    alt, i, j = ev.indices(data["session"], label)
    for k, x in zip(("alternative", "left", "right"), (alt, i, j), strict=True):
        ensure(np.array_equal(data[k], x), "Session pair changed")
    expected = {*ev.META, "alternative", "left", "right"}
    targets = {k: (n, m, np.ones(n, int)) for k in ev.RANKS}
    targets["from_text"] = (m, n, count)
    for k in ev.CONDITIONS:
        name = "error_" + k
        error = data[name]
        ensure(
            error.shape == (n, 7) and (error >= 0).all() and np.isfinite(error).all(),
            "Invalid absolute error",
        )
        expected.add(name)
        for sensor in ("state", "rgb"):
            targets[sensor + "_" + k] = (n, n, np.ones(n, int))
    for key, (rows, size, correct) in targets.items():
        name = "rank_" + key
        order = data[name]
        ensure(order.shape == (rows, 3) and order.dtype.kind in "iu", "Invalid rank shape")
        higher, tie, good = order.astype(np.int64).T
        ensure(
            (
                (higher >= 0)
                & (tie >= good)
                & (good >= 1)
                & (good <= correct)
                & (higher + tie - good <= size - correct)
            ).all(),
            "Impossible rank",
        )
        expected.add(name)
        if key in ev.RANKS and key != "from_text":
            name = "pair_" + key
            ensure(
                data[name].shape == i.shape and (abs(data[name]) <= 4.0001).all(), "Invalid pairing"
            )
            expected.add(name)
    ensure(set(data) == expected, "Ledger fields")


def read(name, part):
    meta, data = audit.checked(ev.ROOT / name / (part + ".npz"), tables.identity(name))
    ensure(meta["protocol"] == ev.protocol(part), "Changed evaluation")
    validate(data, audit.record(bridge_data.INDEX)[part])
    return meta, data


def measure(name, d):
    rows = []
    label = d["label"]
    n, m = len(label), len(np.unique(label))
    wrist = d["wrist_valid"].any(1)
    sets = dict(
        all=np.ones(n, bool),
        novel=~d["familiar"],
        seen=d["familiar"],
        with_wrist=wrist,
        no_wrist=~wrist,
    )
    result = {}

    def ranks(key, group, mask, size, correct):
        hits = spoken_eval.hits(d["rank_" + key])[mask]
        relative = spoken_report.chance(size, correct[mask])
        row = dict(model=name, method=key, subset=group, queries=len(hits), gallery=size)
        for k, rate, uniform in zip(spoken_eval.K, hits.mean(0), relative.mean(0), strict=True):
            row["r" + str(k)] = float(rate)
            row["uniform_r" + str(k)] = float(uniform)
        rows.append(row)
        if group in ("all", "novel", "seen", "instructions"):
            result[group, key] = hits[:, 0]

    for key in ev.RANKS:
        if key == "from_text":
            ranks(key, "instructions", np.ones(m, bool), n, np.bincount(label))
            continue
        for group, mask in sets.items():
            if mask.any():
                ranks(key, group, mask, m, np.ones(n, int))
        margin = d["pair_" + key]
        score = (margin > 0) + 0.5 * (margin == 0)
        rows.append(
            dict(
                model=name,
                method=key,
                subset="assigned",
                queries=len(score),
                gallery=2,
                r1=float(score.mean()),
                uniform_r1=0.5,
            )
        )
        result["assigned", key] = score
    matched = d["session"] == d["session"][d["alternative"]]
    for method in ev.CONDITIONS:
        values = d["error_" + method].astype(float)
        for group, mask in {**sets, "same_session_swap": matched}.items():
            if not mask.any():
                continue
            avg = values[mask].mean(1)
            rows.append(
                dict(
                    model=name,
                    method=method,
                    subset=group,
                    queries=len(avg),
                    mae=float(avg.mean()),
                    arm=float(values[mask, :6].mean()),
                    gripper=float(values[mask, 6].mean()),
                )
            )
            result[group, "error_" + method] = avg
        for k in ("state", "rgb"):
            ranks(k + "_" + method, "all", sets["all"], n, np.ones(n, int))
    return rows, result


def units(data, group):
    sessions = data["session"]
    if group == "assigned":
        return sessions[data["left"]]
    if group == "instructions":
        return np.unique(data["label"])
    if group == "same_session_swap":
        return sessions[sessions == sessions[data["alternative"]]]
    mask = {
        "all": np.ones(len(sessions), bool),
        "seen": data["familiar"],
        "novel": ~data["familiar"],
    }
    return sessions[mask[group]]


def compare(d, a, b=None, *, draws=contrasts.DRAWS):
    comparisons = {}
    for group in ("all", "novel", "seen", "assigned", "instructions", "same_session_swap"):
        if b is None:
            pairs = []
            for k, s in a:
                if k != group:
                    continue
                if s in ev.RANKS and s not in ("full", "from_text"):
                    pairs.append(("full", s))
                for prefix in ("error_", "state_", "rgb_"):
                    if s in {prefix + t for t in ("passive", "persist", "swapped")}:
                        pairs.append((prefix + "guided", s))
            second = a
        else:
            pairs = [(s, s) for k, s in a if k == group]
            second = b
        if not pairs:
            continue
        questions = {
            (x if x == y else x + "_vs_" + y): contrasts.Pair(
                a[group, x], second[group, y], scale=1 if x.startswith("error_") else 100
            )
            for x, y in pairs
        }
        comparisons[group] = contrasts.paired(questions, units(d, group), draws=draws)
    return comparisons


def run(names, part, comparisons, dest, write=False):
    audit.start()
    rows, meta, evidence_by_name = [], {}, {}
    reference = None
    for name in names:
        meta[name], data = read(name, part)
        if reference is None:
            reference = data
        else:
            evidence.exact(
                reference, data, (*ev.META, "left", "right", "alternative", "error_persist")
            )
        scores, evidence_by_name[name] = measure(name, data)
        rows.extend(scores)
        print(
            name,
            [
                (r["method"], r["subset"], round(r.get("r1", r.get("mae")), 5))
                for r in scores
                if (r["method"] == "full" and r["subset"] in ("all", "novel", "assigned"))
                or (r["method"] in ev.CONDITIONS and r["subset"] == "all")
            ],
            flush=True,
        )
    pairs = {}
    for x, y in comparisons:
        pairs[x + "_vs_" + y] = compare(reference, evidence_by_name[x], evidence_by_name[y])
    for key in names:
        pairs[key + "_inputs"] = compare(reference, evidence_by_name[key])
    tables.setfile(dest / (part + ".csv"), tables.csv_text(rows), write)
    tables.setfile(
        dest / (part + ".json"),
        dict(runs=meta, draws=contrasts.DRAWS, seed=contrasts.SEED, comparisons=pairs),
        write,
    )


def captions(names, part, comparisons, dest, write=False):
    metadata = {}
    inputs = {}
    rows = []
    for name in names:
        meta, raw = spoken_report.read(name, part)
        if inputs:
            evidence.exact(inputs[names[0]], raw, spoken_report.ROLES)
        inputs[name] = raw
        metadata[name] = meta
        rows.extend(spoken_report.rows_for(name, part, raw))
    pairs = {x + "_vs_" + y: spoken_report.compare(inputs[x], inputs[y]) for x, y in comparisons}
    tables.setfile(dest / ("spoken_" + part + ".csv"), tables.csv_text(rows), write)
    tables.setfile(
        dest / ("spoken_" + part + ".json"),
        dict(runs=metadata, draws=contrasts.DRAWS, seed=contrasts.SEED, comparisons=pairs),
        write,
    )


def pilots(write=False):
    integration_lock.pilots()
    origin, plain, grouped, future = PILOTS
    captions(
        PILOTS,
        "dev",
        [(plain, origin), (grouped, plain), (future, grouped), (future, origin)],
        DEST,
        write,
    )
    run(
        PILOTS,
        "dev",
        [(plain, origin), (grouped, plain), (future, grouped), (future, origin)],
        DEST,
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    pilots(p.parse_args().write)
