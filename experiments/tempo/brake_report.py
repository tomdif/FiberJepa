"""Compare post-arrival interventions with the immediate predecessor."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.transfer.records import require

from .extra_report import OUT, TAGS, summarize
from .hold_report import trace
from .pace_report import count

BASES = {"brake": ("grace", "five"), "backup": ("brake", "spin")}


def rows(kind):
    path = OUT / kind / "cases.csv"
    summarize(kind, path.read_text())
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(kind):
    previous, name = BASES[kind]
    source = [r for r in rows(previous) if r["policy"] == name]
    key = ["draw", "pair", "start", "travel", "tempo", "recovery"]
    result = {}
    records = rows(kind)
    tags = next(iter(TAGS[kind].values()))
    for tag in tags:
        dest = [r for r in records if r["policy"] == tag]
        require(len(dest) == len(source), "Different schedule")
        for a, b in zip(dest, source, strict=True):
            require(all(a[k] == b[k] for k in key), "Unmatched reference")
        current, baseline = [np.array([int(q["hold"]) for q in r]) for r in (dest, source)]
        if kind == "backup" and tag == "stop":
            require(np.array_equal(current, baseline), "Wrong control")
        changes = []
        for t in (25, 30, 40):
            idx = np.flatnonzero(
                ((current > 0) & (current <= t)) ^ ((baseline > 0) & (baseline <= t))
            )
            for j in idx:
                changes.append(
                    [t, *[int(dest[j][k]) for k in key[:3]], int(baseline[j]), int(current[j])]
                )
        result[tag] = dict(curve=count(baseline, current), changes=changes)
    return dict(
        reference=name, fields=["budget", "draw", "pair", "start", "old", "new"], methods=result
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=list(BASES))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    folder = OUT / args.kind

    def check(path, text):
        if args.write:
            require(args.root is not None, "Specify the release directory")
            with (folder / path).open("x") as f:
                f.write(text)
        else:
            require((folder / path).read_text() == text, "Different results")

    data = collect(args.kind)
    check("comparison.json", json.dumps(data, indent=2) + "\n")
    if args.root and args.kind == "brake":
        check("recovered.csv", trace(args.root / "tempo-brake", "spin"))
    for k, q in data["methods"].items():
        print(k, *(q["curve"][str(t)]["solved"] for t in (25, 30, 40)), len(q["changes"]))


if __name__ == "__main__":
    main()
