"""Regrade each hold and check exactly when the single-attempt rules diverge."""

from __future__ import annotations

import csv
import hashlib
import io

import numpy as np

from experiments.replication.design import COUNT, Body
from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require

from .corner_report import first, hits, verify_npz
from .corner_set import CAPS, END
from .gap_report import LEDGER, audit, params, valid_time
from .handover import ARMS, COMPARISONS, DRAWS, FOLDER, PAIRS, PRIMARY, SEED, TRACES, TRACK, verify
from .pace_report import altered
from .rescue_report import check, events
from .statistics import compare, intervals

HEADER = (
    "fit",
    "pair",
    "policy",
    "start",
    "entry",
    "hold",
    "clear",
    "active",
    "different_from_clear",
    "attempts",
    "second_attempt",
    "different_from_matched",
)
MATCH = {b: a for a, b in TRACK}
MATCH["strict"] = "sixteen"


def attempts(use):
    rise = use & ~np.pad(use[:, :-1], ((0, 0), (1, 0)))
    return rise.sum(1), first(rise.cumsum(1) == 2)


def timing(old, single):
    """When a repetition is suppressed, every earlier decision must match."""
    count, second = attempts(old["override"])
    diff = altered(old["actions"], single["actions"])
    before = (second[:, None] < 0) | (np.arange(1, END + 1)[None] < second[:, None])
    for field in ("actions", "override", "pose", "pusher", "velocity"):
        require(np.array_equal(old[field][before], single[field][before]), "Different before retry")
    require((attempts(single["override"])[0] <= 1).all(), "Unintended retry")
    require(((diff == -1) | ((count >= 2) & (diff >= second))).all(), "Early divergence")
    return diff


def collect(root):
    items = read(LEDGER / "tempo-handover.json")["files"]
    seen = set()
    settings, rows = verify()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for fit in SEEDS:
        for j, (spec, tasks) in enumerate(zip(settings, rows, strict=True)):
            old = {}
            for tag in ARMS:
                data = verify_npz(
                    root / TRACES.name / f"{tag}_s{fit}" / f"trial{j:02d}.npz", items, seen
                )
                old[tag] = data
                z = events(data, Body(**spec["body"]), tasks, old["clear"])
                use = data["override"]
                count, second = attempts(use)
                diff = np.full(COUNT, -1, dtype=int)
                if tag in ("sixteen", "strict"):
                    require(not use[:, :16].any(), "Premature intervention")
                if tag == "strict":
                    diff = altered(old["sixteen"]["actions"], data["actions"])
                    require(
                        (count <= 1).all() and ((diff < 0) | (diff > 16)).all(), "Delay or attempts"
                    )
                elif tag in MATCH:
                    diff = timing(old[MATCH[tag]], data)
                for i in range(COUNT):
                    writer.writerow([fit, j, tag, i, *z[i], count[i], second[i], diff[i]])
    require(seen == set(items), "Unexpected traces")
    return buf.getvalue()


def validate(data):
    base = data["clear"]
    require((base[..., 4] == -1).all(), "Baseline differs")
    for tag, v in data.items():
        check(v[..., :5], base[..., :5])
        active, n, second, diff = v[..., 3], v[..., 5], v[..., 6], v[..., 7]
        require(
            ((0 <= n) & (n <= 4) & (n <= active) & ((n == 0) == (active == 0))).all(), "Attempts"
        )
        require(
            valid_time(second, END).all() and ((n >= 2) == (second > 0)).all(), "Second attempt"
        )
        require(valid_time(diff, END).all(), "Difference time")
        if tag not in MATCH:
            require((diff == -1).all(), "No paired reference")
            continue
        ref = data[MATCH[tag]]
        require((n <= 1).all(), "More than one attempt")
        if tag == "strict":
            require(((diff < 0) | (diff > 16)).all(), "First 16 changed")
        else:
            t = ref[..., 6]
            require(((diff < 0) | ((t > 0) & (diff >= t))).all(), "Early divergence")
            require(np.array_equal(n, np.minimum(1, ref[..., 5])), "First attempt")
        check(np.concatenate((v[..., :4], diff[..., None]), -1), ref[..., :5])


def parse(records):
    stream = csv.reader(io.StringIO(records))
    require(tuple(next(stream, [])) == HEADER, "Header")
    data = {tag: np.empty((PAIRS, COUNT, len(SEEDS), len(HEADER) - 4), dtype=int) for tag in ARMS}
    for f, fit in enumerate(SEEDS):
        for j in range(PAIRS):
            for tag in ARMS:
                for i in range(COUNT):
                    row = next(stream, None)
                    require(
                        row
                        and len(row) == len(HEADER)
                        and row[:4] == [str(fit), str(j), tag, str(i)],
                        "Row identity",
                    )
                    data[tag][j, i, f] = [int(x) for x in row[4:]]
    require(next(stream, None) is None, "Trailing data")
    validate(data)
    return data


def summarize(records, draws=DRAWS):
    data = parse(records)
    arms = {}
    deltas = []
    labels = []
    for tag, v in data.items():
        h, c, n = v[..., 1], v[..., 2], v[..., 5]
        arms[tag] = dict(
            by={str(k): int(hits(h, k).sum()) for k in CAPS},
            clear_by={str(k): int(hits(c, k).sum()) for k in CAPS},
            by_fit=(h > 0).sum((0, 1)).tolist(),
            by_pair=(h > 0).sum((1, 2)).tolist(),
            active_steps=int(v[..., 3].sum()),
            repeated=int((n > 1).sum()),
            changed_vs_matched=int((v[..., 7] > 0).sum()),
            never_cleared_misses=int(((h < 0) & (c < 0)).sum()),
        )
    contrasts = {}
    for a, b in COMPARISONS:
        key = a + "_minus_" + b
        curve = {}
        for k in CAPS:
            x = hits(data[a][..., 1], k)
            y = hits(data[b][..., 1], k)
            delta = x.astype(int) - y.astype(int)
            stats = compare(delta)
            deltas.append(100.0 * delta.mean((1, 2)))
            labels.append(stats)
            curve[str(k)] = stats
        contrasts[key] = curve
    ci = intervals(np.stack(deltas, 1), [0.95] * len(labels), draws, SEED)
    for item, bounds in zip(labels, ci, strict=True):
        item["interval95_pp"] = bounds
    return dict(
        sha256=hashlib.sha256(records.encode()).hexdigest(),
        draws=draws,
        bootstrap=SEED,
        primary=list(PRIMARY),
        n=PAIRS * COUNT * len(SEEDS),
        arms=arms,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    obj = audit(FOLDER, params(__doc__), collect, summarize)
    for tag, arm in obj["arms"].items():
        print(tag, *arm["by"].values(), arm["repeated"], arm["never_cleared_misses"])
    a, b, t = PRIMARY
    result = obj["contrasts"][a + "_minus_" + b][str(t)]
    print("Primary", result["gain_pp"], result["interval95_pp"], result["wins"], result["losses"])
