"""Paired uncertainty for memory transfer from a previous physical job."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import intervals, value
from experiments.transfer.records import read, require, sha

from .continuity import (
    ARMS,
    BOOTSTRAP,
    COUNT,
    DOC,
    DRAWS,
    EXTRA,
    GROUPS,
    LEAD,
    LEVEL,
    LOCK,
    PRIMARY,
    SEEDS,
    STEPS,
    TRACES,
    audit,
    check,
    load,
    location,
    runs,
)
from .pilot_report import comparison

LEDGER = Path("benchmarks/artifacts/slip-continuity.json")
COLS = ("pair", "task", "arm", "fit", "condition", "mu", "entered", "held")
FAMILY = 1.0 - 0.05 / len(PRIMARY)
TOLERANCE = 1.0
SETS = {"pooled": [0, 1], "lower": [0], "higher": [1]}


def reconstruct(folder, specs, tasks, grips):
    hashes = read(LEDGER)["files"]
    used = set()
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLS)
    for j, levels in enumerate(grips):
        cache = {}
        reference = {}
        for arm, seed in runs():
            prev = arm == LEAD
            idx = j if prev else j + GROUPS
            group = (prev, seed)
            for k, mu in enumerate(levels):
                p = location(arm, seed, k, j)
                key = str(TRACES / p)
                require(key not in used and sha(folder / p) == hashes[key]["sha256"], "Checksum")
                used.add(key)
                d = load(folder / p)
                ref = reference.setdefault(group, d)
                first, last = audit(
                    d, ref, cache.setdefault(group, {}), mu, k, arm, specs[idx], tasks[idx]
                )
                if not prev:
                    common = reference[(False, SEEDS[0])]
                    for col in ("geometry", "goal", "estimated", "matrix"):
                        require(np.array_equal(d[col], common[col]), "Fit-dependent scene")
                    require(
                        np.array_equal(d["observation"][:, 0], common["observation"][:, 0]), "View"
                    )
                for i in range(COUNT):
                    writer.writerow([j, i, arm, seed, LEVEL[k], mu, first[i], last[i]])
    require(used == set(hashes), "Trace coverage")
    return stream.getvalue()


def decode(text, grips):
    data = {
        tag: np.full(
            (len(grips), 1 if tag == LEAD else len(SEEDS), len(LEVEL), COUNT, 2), -99, np.int32
        )
        for tag in (LEAD, *ARMS)
    }
    rows = csv.reader(io.StringIO(text))
    require(next(rows) == list(COLS), "Header")
    for j, levels in enumerate(grips):
        for arm, seed in runs():
            for k, mu in enumerate(levels):
                for i in range(COUNT):
                    row = next(rows, [])
                    require(
                        len(row) == len(COLS)
                        and row[:5] == [str(j), str(i), arm, str(seed), LEVEL[k]]
                        and float(row[5]) == mu,
                        "Ledger order",
                    )
                    data[arm][j, SEEDS.index(seed), k, i] = [int(n) for n in row[6:]]
    require(next(rows, None) is None, "Extra rows")
    for d in data.values():
        start, end = d[..., 0], d[..., 1]
        require(((start == -1) | ((start > 0) & (start <= STEPS))).all(), "Bad entry")
        require(
            ((end == -1) | ((start > 0) & (end >= start + 9) & (end <= STEPS))).all(), "Bad hold"
        )
    return data


def paired(solved, u, v):
    # "either" is a policy value, not additional trials. Use the same
    # reference for both source possibilities in this one contrast.
    if u == "either":
        require(v == "reset", "Unexpected mixture control")
        a = np.stack((solved["agree"], solved["agree_wrong"]), axis=-1)
        b = np.broadcast_to(solved[v][..., None], a.shape)
    else:
        a, b = solved[u], solved[v]
    row, diff = comparison(a, b)
    row.update(
        reference_trials=int(solved[v].size),
        tied_pairs=len(diff) - row["improved_pairs"] - row["worse_pairs"],
        by_fit_pp=[value(100 * z.mean()) for z in np.moveaxis(a.astype(float) - b, 1, 0)],
    )
    return row, diff


def score(arrays, draws=DRAWS):
    results = dict(
        registration=sha(LOCK),
        draws=draws,
        groups=len(arrays[LEAD]),
        family_level=FAMILY,
        attempts=sum(int(a[..., 0].size) for a in arrays.values()),
        arms={},
        contrasts={},
    )
    todo = []
    for label, indices in SETS.items():
        solved = {}
        for arm, d in arrays.items():
            selected = d[:, :, indices]
            first, hold = selected[..., 0], selected[..., 1]
            win = hold > 0
            solved[arm] = win
            row = dict(
                n=int(hold.size),
                hits=int(win.sum()),
                pct=value(100 * win.mean()),
                by_fit=win.sum((0, 2, 3)).tolist(),
                by_group=win.sum((1, 2, 3)).tolist(),
                never=int((first < 0).sum()),
                late=int((first > STEPS - 9).sum()),
                lost=int(((first > 0) & (first <= STEPS - 9) & ~win).sum()),
            )
            require(
                row["hits"] + row["never"] + row["late"] + row["lost"] == row["n"], "Accounting"
            )
            results["arms"].setdefault(arm, {})[label] = row
            todo.append((row, "interval95_pct", win.mean((1, 2, 3)), 0.95))
        for u, v in (*PRIMARY, *EXTRA):
            row, diff = paired(solved, u, v)
            row["primary"] = label == "pooled" and (u, v) in PRIMARY
            todo.append((row, "interval95_pp", diff, 0.95))
            if row["primary"]:
                todo.append((row, "family_interval_pp", diff, FAMILY))
            results["contrasts"].setdefault(u + "__" + v, {})[label] = row
    bounds = intervals(
        np.column_stack([100 * x for _, _, x, _ in todo]), [q for *_, q in todo], draws, BOOTSTRAP
    )
    for (row, key, _, _), ci in zip(todo, bounds, strict=True):
        row[key] = ci
    for u, v in PRIMARY:
        row = results["contrasts"][u + "__" + v]["pooled"]
        if u == "agree_wrong" and v == "reset":
            row["tolerance_pp"] = TOLERANCE
            row["within_tolerance"] = row["family_interval_pp"][0] > -TOLERANCE
        else:
            row["evidence_of_gain"] = row["family_interval_pp"][0] > 0
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    inputs = check()
    table = DOC / "attempts.csv"
    text = reconstruct(args.traces, *inputs) if args.traces else table.read_text()
    r = score(decode(text, inputs[-1]))
    encoded = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.out:
        require(args.traces, "Physical trials required")
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "attempts.csv").write_text(text)
        (args.out / "summary.json").write_text(encoded)
    else:
        require(
            text == table.read_text() and encoded == (DOC / "summary.json").read_text(),
            "Result changed",
        )
    print(r["attempts"], "previous and target attempts")
    for arm, entry in r["arms"].items():
        print(arm, entry["pooled"]["hits"], *[entry[k]["pct"] for k in SETS])
    for u, v in PRIMARY:
        item = r["contrasts"][u + "__" + v]["pooled"]
        print(u, v, item["pp"], item["family_interval_pp"], item["wins"], item["losses"])
