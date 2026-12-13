"""Regrade the timing experiment and compute paired intervals over unseen pairs."""

from __future__ import annotations

import argparse
import csv
import io
import json
from math import comb
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body
from experiments.transfer.design import HOLD, SEEDS
from experiments.transfer.records import read, require, sha

from .extension_panel import (
    ARMS,
    BOOTSTRAP,
    BUDGETS,
    COMPARISONS,
    LOCK,
    PAIRS,
    PRIMARY,
    RESAMPLES,
    ROOT,
    STEPS,
    TRACES,
    check,
    paired,
    relative,
)
from .pace_report import altered
from .statistics import compare, grade, intervals, value

COLS = ("pair", "start", "fit", "policy", "entry", "hold", "changed_from_strict")
MANIFEST = ROOT.parents[1] / "artifacts/tempo-extensions.json"


def reconstruct(directory, specs, cases):
    expected = read(MANIFEST)["files"]
    used = set()
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLS)
    for j, (spec, tasks) in enumerate(zip(specs, cases, strict=True)):
        body = Body(**spec["body"])
        for fit in SEEDS:
            for tag in ARMS:
                file = relative(tag, fit, j)
                key = str(TRACES / file)
                require(sha(directory / file) == expected[key]["sha256"], key)
                used.add(key)
                with np.load(directory / file, allow_pickle=False) as f:
                    data = dict(f)
                require(all(np.isfinite(a).all() for a in data.values()), "Nonfinite trace")
                actions = data["actions"]
                require(actions.shape == (COUNT, STEPS, 2) and abs(actions).max() <= 1, "Action")
                require(data["pose"].shape == (COUNT, STEPS, 3), "Pose")
                entry, finish = grade(tasks, body, data["pose"])
                require(np.array_equal(data["first"], entry), "Entry")
                require(np.array_equal(data["hold"], finish), "Finish")
                if tag == "strict":
                    ref = data
                else:
                    paired(ref, data, tag)
                diff = altered(ref["actions"], actions)
                for i in range(COUNT):
                    writer.writerow([j, i, fit, tag, entry[i], finish[i], diff[i]])
    require(used == set(expected), "Archive coverage")
    return output.getvalue()


def load(text):
    rows = csv.reader(io.StringIO(text))
    require(tuple(next(rows)) == COLS, "Header")
    array = np.empty((PAIRS, COUNT, len(SEEDS), len(ARMS), 3), dtype=np.int64)
    for j in range(PAIRS):
        for s, fit in enumerate(SEEDS):
            for k, tag in enumerate(ARMS):
                for i in range(COUNT):
                    row = next(rows)
                    require(row[:4] == [str(j), str(i), str(fit), tag], "Pairing")
                    array[j, i, s, k] = list(map(int, row[4:]))
    require(next(rows, None) is None, "Extra rows")
    start, end, change = array.transpose(4, 0, 1, 2, 3)
    require(((start == -1) | ((start > 0) & (start <= STEPS))).all(), "Entry bounds")
    require(
        ((end == -1) | ((start > 0) & (end >= start + HOLD - 1) & (end <= STEPS))).all(),
        "Premature finish",
    )
    require(((change == -1) | ((change > 0) & (change <= STEPS))).all(), "Changes")
    require((change[..., 0] == -1).all(), "Reference")
    for tag in ("recovery", "grace", "spin"):
        delta = change[..., ARMS.index(tag)]
        require(((delta == -1) | (delta > 16)).all(), "Early change")
    for k, tag in enumerate(ARMS):
        last = np.where(change[..., k] < 0, STEPS, change[..., k] - 1)
        for a in (start, end):
            require(
                np.array_equal(
                    np.where(a[..., 0] <= last, a[..., 0], -1),
                    np.where(a[..., k] <= last, a[..., k], -1),
                ),
                "Divergence before action change " + tag,
            )
    return start, end, change


def sign_p(plus, minus):
    """Two-sided sign check on the non-tied pairs for a different estimand."""
    n = plus + minus
    return min(1.0, 2.0 * sum(comb(n, j) for j in range(min(plus, minus) + 1)) / (2**n))


def outcomes(first, last, t):
    solved = (last > 0) & (last <= t)
    missed = (first <= 0) | (first > t)
    late = (first > t - HOLD + 1) & ~missed
    lost = ~solved & ~missed & ~late
    return solved, dict(
        solved=int(solved.sum()),
        attempts=solved.size,
        rate_pct=value(100.0 * solved.mean()),
        never=int(missed.sum()),
        late=int(late.sum()),
        lost_hold=int(lost.sum()),
        by_seed=solved.sum((0, 1)).tolist(),
        all_three=int(solved.all(-1).sum()),
        none=int((~solved).all(-1).sum()),
        pairs_with_misses=int((~solved).any((1, 2)).sum()),
    )


def analyze(text, draws=RESAMPLES):
    start, end, change = load(text)
    scores, curves, contrasts = {}, {}, {}
    entries = []
    for k, tag in enumerate(ARMS):
        f, h = start[..., k], end[..., k]
        curves[tag] = dict(
            finish_histogram=np.bincount(h.clip(0).ravel(), minlength=1 + STEPS).tolist(),
            early_changes=int(((change[..., k] > 0) & (change[..., k] <= 16)).sum()),
            at={},
        )
        for t in BUDGETS:
            score, row = outcomes(f, h, t)
            scores[tag, t] = score
            curves[tag]["at"][str(t)] = row
            entries.append((row, "interval95_pct", score))
    for u, v in COMPARISONS:
        name = u + "__" + v
        contrasts[name] = {}
        for t in BUDGETS:
            diff = scores[u, t].astype(int) - scores[v, t]
            r = compare(diff)
            r.update(
                primary=(u, v, t) == PRIMARY,
                sign_p=sign_p(r["pair_wins"], r["pair_losses"]),
            )
            entries.append((r, "interval95_pp", diff))
            contrasts[name][str(t)] = r
    columns = np.stack([100.0 * a.mean((1, 2)) for _, _, a in entries], 1)
    ci = intervals(columns, [0.95] * len(entries), draws, BOOTSTRAP)
    for (r, key, _), interval in zip(entries, ci, strict=True):
        r[key] = interval
    primary = contrasts["__".join(PRIMARY[:2])][str(PRIMARY[2])]
    return dict(
        registration=sha(LOCK),
        records=start.size,
        pairs=PAIRS,
        starts=COUNT,
        fits=list(SEEDS),
        resamples=draws,
        primary=list(PRIMARY),
        positive_primary=primary["interval95_pp"][0] > 0,
        estimates=curves,
        comparisons=contrasts,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    specs, cases = check()
    if args.traces:
        text = reconstruct(args.traces, specs, cases)
    else:
        text = (ROOT / "attempts.csv").read_text()
    result = analyze(text)
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        require(args.traces, "Regenerate from complete records")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "attempts.csv").write_text(text)
        (args.out / "summary.json").write_text(encoded)
    else:
        require(text == (ROOT / "attempts.csv").read_text(), "Changed attempts")
        require(encoded == (ROOT / "summary.json").read_text(), "Changed statistics")
    print("Verified", result["records"], "timing attempts")
    for tag, v in result["estimates"].items():
        print(tag, [v["at"][str(t)]["solved"] for t in BUDGETS])
    p = result["comparisons"]["__".join(PRIMARY[:2])][str(PRIMARY[2])]
    print(PRIMARY, p["wins"], p["losses"], p["gain_pp"], p["interval95_pp"])


if __name__ == "__main__":
    main()
