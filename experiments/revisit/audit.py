"""Regrade the public replay and check the initial pixels and goals against Orbit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.orbit.audit import FIELDS, parse
from experiments.orbit.checkpoints import OUT as ORIGINAL
from experiments.paarbench.analyze_frozen import HASH, PANELS, audit
from experiments.paarbench.paired import clustered, compare
from experiments.paarbench.references import KEYS, cases, verify
from experiments.paarbench.registry import HERE, sha
from experiments.paarbench.registry import check as parent

from .run import ARMS, FITS, FOLDER, check, read


def schedule():
    for panel in PANELS:
        for arm in ARMS:
            for fit in FITS:
                for label in cases(panel):
                    yield arm, fit, label


def build(root):
    ledger = read(HERE.parent / "artifacts/revisit.json")["files"]
    design = parent()
    seen = set()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for arm, fit, label in schedule():
        _, shape, seed, index, *_ = label
        if index == 0:
            name = "plus" if shape == "+" else shape
            short = Path(arm) / f"{name}_e{seed}_s{fit}.json"
            key = str(Path("results/revisit") / short)
            path = root / short
            verify(key not in seen and sha(path) == ledger[key]["sha256"], "Trace hash")
            seen.add(key)
            meta = read(path)
            batch = meta.pop("rows")
            verify(
                meta
                == dict(
                    fit=fit,
                    shape=shape,
                    cohort=seed,
                    kind="test",
                    tag=arm,
                    replayed=True,
                    targets=design["targets"][shape],
                    revision=design["benchmark"],
                ),
                "Different conditions",
            )
            verify(len(batch) == 50, "Batch count")
        row = batch[index]
        verify([int(row[k]) for k in KEYS[3:]] == list(label[3:]), "Source or reset")
        verify(
            row["environment_seed"] == seed * 50 + index + 1 and np.abs(row["commands"]).max() <= 1,
            "Command record",
        )
        first = audit(row)
        frames = row["frames"]
        verify(len(frames) == 100 and all(HASH.fullmatch(k) for k in frames), "Frame hashes")
        h = hashlib.sha256("".join(frames).encode("ascii")).hexdigest()
        writer.writerow(
            ["test", arm, fit, *label, row["start"], row["goal"], first, row["action_sha256"], h]
        )
    verify(seen == set(ledger), "Extra files")
    return buf.getvalue()


def match(text, previous):
    reader = csv.DictReader(io.StringIO(text))
    verify(reader.fieldnames == FIELDS, "Fields")
    same = {}
    table = defaultdict(list)
    for arm, fit, label in schedule():
        row = next(reader, None)
        verify(
            row and list(row.values())[:-5] == list(map(str, ["test", arm, fit, *label])),
            "Row identity",
        )
        verify(all(HASH.fullmatch(row[v]) for v in FIELDS[-5:] if v != "first"), "Expected digests")
        target = previous[arm, fit, *label[:4]]
        verify(row["initial"] == target["initial"] and row["goal"] == target["goal"], "Images")
        item = same.setdefault(arm, {}).setdefault(label[1], dict(trials=0, commands=0, frames=0))
        item["trials"] += 1
        for k in ("commands", "frames"):
            item[k] += int(row[k] == target[k])
        t = int(row["first"])
        verify(t in range(0, 101, 5), "First check")
        table[arm, fit, label[0]].append(t)
    verify(next(reader, None) is None, "Trailing rows")
    return same, table


def contrast(a, b, labels):
    verify(a.shape == b.shape == (len(labels), len(FITS)), "Expected a measurement per fit")
    episodes = np.array([row[5] for row in labels])
    shapes = np.array([row[1] for row in labels])
    unique = np.array([not row[7] for row in labels])
    out = {}
    for cap in (25, 100):
        diff = ((a > 0) & (a <= cap)).astype(int) - ((b > 0) & (b <= cap)).astype(int)
        d = diff.mean(1)[:, None]
        result = dict(
            **clustered(episodes, d, shapes)[0],
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
        if labels[0][0] == "pushobj":
            result["excluding_selection"] = dict(
                **clustered(episodes, d, shapes, keep=unique)[0], n=int(unique.sum())
            )
        out[str(cap)] = result
    return out


def analyze(text):
    check()
    reference = (ORIGINAL / "test.csv").read_text()
    verify(
        hashlib.sha256(reference.encode()).hexdigest() == read(ORIGINAL / "test.json")["sha256"],
        "Changed comparator",
    )
    earlier = parse(reference, False)
    previous = {}
    for r in csv.DictReader(io.StringIO(reference)):
        if r["method"] in ("rim", "motion"):
            key = (
                "space" if r["method"] == "rim" else "motion",
                int(r["fit"]),
                r["setting"],
                r["shape"],
                int(r["cohort"]),
                int(r["local"]),
            )
            verify(key not in previous, "Duplicate comparator")
            previous[key] = r
    same, table = match(text, previous)
    panels = {}
    for panel in PANELS:
        first = {tag: np.array([table[tag, fit, panel] for fit in FITS]).T for tag in ARMS}
        rim = np.array([earlier["test", "rim", fit, panel] for fit in FITS]).T
        panels[panel] = dict(
            methods={tag: compare(panel, arr) for tag, arr in first.items()},
            space_minus={
                tag: contrast(first["space"], val, cases(panel))
                for tag, val in (("rim", rim), ("motion", first["motion"]))
            },
        )
    return dict(
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        reference_sha256=hashlib.sha256(reference.encode()).hexdigest(),
        same_as_original=same,
        panels=panels,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records = FOLDER / "cases.csv"
    summary = FOLDER / "summary.json"
    text = build(args.root) if args.root else records.read_text()
    obj = analyze(text)
    if args.write:
        verify(args.root and not records.exists() and not summary.exists(), "Require new export")
        records.write_text(text)
        summary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    verify(text == records.read_text() and obj == read(summary), "Export changed")
    for panel, stats in obj["panels"].items():
        print(
            panel,
            {k: v["all"]["hits"] for k, v in stats["methods"].items()},
            stats["space_minus"]["rim"]["100"],
        )


if __name__ == "__main__":
    main()
