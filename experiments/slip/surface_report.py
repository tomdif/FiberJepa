"""Regrade all grip transfer trials and resample complete shape / camera groups."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import intervals, value
from experiments.transfer.records import read, require, sha

from .pilot_report import comparison, inspect
from .surface import (
    ARMS,
    BOOTSTRAP,
    COUNT,
    DOC,
    DRAWS,
    EXTRA,
    GROUPS,
    LEVEL,
    LOCK,
    OLD,
    PRIMARY,
    SEEDS,
    STEPS,
    TRACES,
    check,
    load,
    relative,
    runs,
)

COLS = ("pair", "task", "arm", "fit", "condition", "mu", "entered", "held")
LEDGER = OLD / "slip-transfer.json"
CONDITIONS = {"shift": (1, 2), "nominal": (0,), "lower": (1,), "higher": (2,)}
FAMILY = 1 - 0.05 / len(PRIMARY)


def reconstruct(directory, specs, tasks, values):
    files = read(LEDGER)["files"]
    used = set()
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLS)
    for j, (spec, rows, grips) in enumerate(zip(specs, tasks, values, strict=True)):
        ref = None
        for tag, seed in runs():
            initial = None
            for label, mu in zip(LEVEL, grips, strict=True):
                rel = relative(tag, seed, label, j)
                key = str(TRACES / rel)
                f = directory / rel
                require(key not in used and sha(f) == files[key]["sha256"], "Trace hash")
                used.add(key)
                d = load(f)
                if ref is None:
                    ref = d
                first, last = inspect(d, mu, spec, rows, ref, initial)
                if initial is None:
                    initial = d["actions"]
                for i in range(COUNT):
                    writer.writerow([j, i, tag, seed, label, mu, first[i], last[i]])
    require(used == set(files), "Trace coverage")
    return out.getvalue()


def decode(text, values):
    result = {
        name: np.full(
            (GROUPS, 1 if name == "tempo" else len(SEEDS), len(LEVEL), COUNT, 2),
            -99,
            dtype=np.int32,
        )
        for name in ("tempo", *ARMS)
    }
    rows = csv.reader(io.StringIO(text))
    require(next(rows) == list(COLS), "Header")
    for j, grips in enumerate(values):
        for tag, seed in runs():
            for k, (label, mu) in enumerate(zip(LEVEL, grips, strict=True)):
                for i in range(COUNT):
                    row = next(rows)
                    require(
                        row[:5] == [str(j), str(i), tag, str(seed), label]
                        and float(row[5]) == mu
                        and len(row) == len(COLS),
                        "Trace order",
                    )
                    result[tag][j, SEEDS.index(seed), k, i] = list(map(int, row[6:]))
    require(next(rows, None) is None, "Unexpected row")
    for arr in result.values():
        entry, held = arr[..., 0], arr[..., 1]
        require(((entry == -1) | ((entry >= 1) & (entry <= STEPS))).all(), "Bad entry")
        require(
            ((held == -1) | ((entry > 0) & (held >= entry + 9) & (held <= STEPS))).all(), "Bad hold"
        )
    return result


def score(arrays, draws=DRAWS):
    entries = []
    result = {
        "registration": sha(LOCK),
        "draws": draws,
        "family_level": FAMILY,
        "arms": {},
        "contrasts": {},
    }
    result["attempts"] = sum(int(a[..., 0].size) for a in arrays.values())
    for name, idx in CONDITIONS.items():
        levels = list(idx)
        solved = {}
        for tag, input_data in arrays.items():
            x = input_data[:, :, levels, :, :]
            first, hold = x[..., 0], x[..., 1]
            hit = hold > 0
            solved[tag] = hit
            timely = (first > 0) & (first <= STEPS - 9)
            row = dict(
                n=int(hit.size),
                hits=int(hit.sum()),
                pct=value(100 * hit.mean()),
                by_fit=hit.sum((0, 2, 3)).tolist(),
                by_group=hit.sum((1, 2, 3)).tolist(),
                never=int((first < 0).sum()),
                late=int((first > STEPS - 9).sum()),
                lost=int((timely & ~hit).sum()),
                all_models=int(hit.all(1).sum()),
                none=int((~hit).all(1).sum()),
            )
            require(
                row["n"] == row["hits"] + row["never"] + row["late"] + row["lost"], "Accounting"
            )
            result["arms"].setdefault(tag, {})[name] = row
            entries.append((row, "interval95_pct", hit.mean((1, 2, 3)), 0.95))
        for u, v in (*PRIMARY, *EXTRA):
            # The one Tempo outcome for a start is a fixed reference shared by
            # the three fits. It remains one trial in the baseline statistics.
            a, b = np.broadcast_arrays(solved[u], solved[v])
            row, by_pair = comparison(a, b)
            row["paired_uses_of_reference"] = v == "tempo"
            row["by_fit_pp"] = [value(100 * z) for z in (a.astype(float) - b).mean((0, 2, 3))]
            row["primary"] = name == "shift" and (u, v) in PRIMARY
            row["tied_pairs"] = len(a) - row["improved_pairs"] - row["worse_pairs"]
            entries.append((row, "interval95_pp", by_pair, 0.95))
            if row["primary"]:
                entries.append((row, "family_interval_pp", by_pair, FAMILY))
            result["contrasts"].setdefault(u + "__" + v, {})[name] = row
    bounds = intervals(
        np.stack([100 * val for _, _, val, _ in entries], 1),
        [q for *_, q in entries],
        draws,
        BOOTSTRAP,
    )
    for (row, k, _, _), ci in zip(entries, bounds, strict=True):
        row[k] = ci
    for u, v in PRIMARY:
        row = result["contrasts"][u + "__" + v]["shift"]
        row["evidence_of_gain"] = row["family_interval_pp"][0] > 0
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    specs, tasks, values = check()
    text = (
        reconstruct(a.traces, specs, tasks, values)
        if a.traces
        else (DOC / "attempts.csv").read_text()
    )
    result = score(decode(text, values))
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.out:
        require(a.traces, "Physical records needed")
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "attempts.csv").write_text(text)
        (a.out / "summary.json").write_text(encoded)
    else:
        require(
            text == (DOC / "attempts.csv").read_text()
            and encoded == (DOC / "summary.json").read_text(),
            "Changed measurement",
        )
    print(result["attempts"], "grip transfer trials")
    for k, entry in result["arms"].items():
        print(k, *[entry[key]["pct"] for key in CONDITIONS])
    for u, v in PRIMARY:
        r = result["contrasts"][u + "__" + v]["shift"]
        print(u, v, r["pp"], r["family_interval_pp"], r["wins"], r["losses"])


if __name__ == "__main__":
    main()
