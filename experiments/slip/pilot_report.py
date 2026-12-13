"""Audit identical initial views and controller actions before grip can be seen."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import grade, intervals
from experiments.transfer.records import read, require, sha

from .model import MODES
from .pilot import COUNT, GROUPS, LEVELS, RESULTS, STEPS, Body, sample

OUT = Path("benchmarks/slip/pilot")
LEDGER = Path("benchmarks/artifacts/slip-pilot.json")
TAGS = ("tempo", *MODES, "forget")
COLS = ("pair", "start", "fit", "policy", "grip", "entry", "hold")
COMP = (
    ("shear", "pressure"),
    ("shear", "visual"),
    ("shear", "static"),
    ("shear", "motion"),
    ("shear", "forget"),
    ("pressure", "visual"),
    ("visual", "static"),
    ("label", "shear"),
    *((tag, "tempo") for tag in TAGS[1:]),
)


def inspect(d, mu, spec, cases, ref, initial):
    require(float(d["mu"]) == mu and d["rng"] == spec["rng"], "Mismatched setting")
    require(all(np.isfinite(v).all() for v in d.values()), "Nonfinite trace")
    actions = d["actions"]
    require(actions.shape == (COUNT, STEPS, 2) and np.abs(actions).max() <= 1, "Action bounds")
    require(d["pose"].shape == (COUNT, STEPS, 3) and not d["override"].any(), "Episode")
    for key in ("matrix", "estimated", "geometry", "goal"):
        require(np.array_equal(ref[key], d[key]), "Goal or calibration changed")
    require(
        np.array_equal(ref["observation"][:, 0], d["observation"][:, 0]), "Initial view changed"
    )
    if initial is not None:
        require(
            np.array_equal(actions[:, 0], initial[:, 0]), "Action differs before observing grip"
        )
    first, last = grade(cases, Body(**spec["body"]), d["pose"])
    require(np.array_equal(d["first"], first) and np.array_equal(d["hold"], last), "Event")
    return first, last


def reconstruct(directory, specs, tasks, tags, levels, fits, ledger=None):
    used = set()
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(COLS)
    for j, (spec, cases) in enumerate(zip(specs, tasks, strict=True)):
        for fit in fits:
            ref = None
            for tag in tags:
                initial = None
                for k, mu in enumerate(levels):
                    file = directory / f"{tag}_s{fit}" / f"level{k}" / f"pair{j:03d}.npz"
                    if ledger is not None:
                        key = str(ledger[0] / file.relative_to(directory))
                        require(sha(file) == ledger[1][key]["sha256"], "Digest")
                        used.add(key)
                    with np.load(file, allow_pickle=False) as f:
                        d = dict(f)
                    if ref is None:
                        ref = d
                    first, last = inspect(d, mu, spec, cases, ref, initial)
                    if initial is None:
                        initial = d["actions"]
                    for i in range(COUNT):
                        w.writerow([j, i, fit, tag, mu, first[i], last[i]])
    if ledger is not None:
        require(set(ledger[1]) == used, "Unexpected archived traces")
    return stream.getvalue()


def decode(text, groups, tags, levels, fits):
    records = csv.reader(io.StringIO(text))
    require(next(records) == list(COLS), "Header")
    raw = np.zeros((groups, len(fits), len(tags), len(levels), COUNT, 2), dtype=np.int32)
    for j, block in enumerate(raw):
        for fit, arms in zip(fits, block, strict=True):
            for tag, conditions in zip(tags, arms, strict=True):
                for mu, cases in zip(levels, conditions, strict=True):
                    for i in range(COUNT):
                        row = next(records)
                        require(
                            row[:5] == list(map(str, (j, i, fit, tag, mu))) and len(row) == 7,
                            "Order",
                        )
                        cases[i] = [int(x) for x in row[5:]]
    require(next(records, None) is None, "Extra rows")
    a, b = raw[..., 0], raw[..., 1]
    require(((a == -1) | ((a > 0) & (a <= STEPS))).all(), "Entry")
    require(((b == -1) | ((a > 0) & (b >= a + 9) & (b <= STEPS))).all(), "Hold")
    return {tag: b[:, :, k] > 0 for k, tag in enumerate(tags)}


def comparison(a, b):
    diff = a.astype(int) - b.astype(int)
    by_pair = diff.reshape(len(diff), -1).mean(1)
    return dict(
        n=int(diff.size),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        improved_pairs=int((by_pair > 0).sum()),
        worse_pairs=int((by_pair < 0).sum()),
        pp=round(100 * float(by_pair.mean()), 7),
    ), by_pair


def analyze(text, groups, tags, levels, fits, comparisons, draws=20000, seed=908163):
    success = decode(text, groups, tags, levels, fits)
    buckets = {str(k): [i] for i, k in enumerate(levels)}
    buckets["shift"] = [i for i, k in enumerate(levels) if k != 0.3]
    attempts = groups * len(fits) * COUNT
    result = dict(
        groups=groups,
        fits=list(fits),
        levels=list(levels),
        attempts=attempts * len(tags) * len(levels),
        scores={},
        contrasts={},
    )
    entries = []
    for name, subset in buckets.items():
        selected = {k: a[:, :, subset, :] for k, a in success.items()}
        result["scores"][name] = {
            k: dict(solved=int(a.sum()), n=int(a.size), by_pair=a.sum((1, 2, 3)).tolist())
            for k, a in selected.items()
        }
        for first, second in comparisons:
            row, values = comparison(selected[first], selected[second])
            result["contrasts"].setdefault(first + "__" + second, {})[name] = row
            entries.append((row, values))
    estimates = np.stack([100 * x for _, x in entries], 1)
    ci = intervals(estimates, [0.95] * len(entries), draws, seed)
    for (row, _), interval in zip(entries, ci, strict=True):
        row["interval95_pp"] = interval
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    specs, tasks = sample()
    path = OUT / "attempts.csv"
    if a.root:
        text = reconstruct(
            a.root, specs, tasks, TAGS, LEVELS, (0,), (RESULTS, read(LEDGER)["files"])
        )
    else:
        text = path.read_text()
    record = analyze(text, GROUPS, TAGS, LEVELS, (0,), COMP)
    details = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if a.write:
        require(a.root, "Expected physical records")
        OUT.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
        (OUT / "summary.json").write_text(details)
    require(
        text == path.read_text() and details == (OUT / "summary.json").read_text(), "Changed grade"
    )
    for tag in TAGS:
        print(tag, *[v[tag]["solved"] for v in record["scores"].values()])
    print("Verified", record["attempts"], "attempts")


if __name__ == "__main__":
    main()
