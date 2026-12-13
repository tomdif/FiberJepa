"""Independently score every five-command checkpoint and match the original starts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.paarbench.analyze_frozen import HASH, PANELS, audit
from experiments.paarbench.paired import clustered, compare, summary
from experiments.paarbench.references import KEYS, cases, verify
from experiments.paarbench.registry import HERE, sha
from experiments.paarbench.registry import check as parent

from .checkpoints import FITS, OUT
from .study import ARMS, check, read

QUICK = ("standard", "staged")
DEV = (*QUICK, "reposition", "forecast", "rim")
ORDER = ("T", "L", "Z", "+")
FIELDS = ["kind", "method", "fit", *KEYS, "initial", "goal", "first", "commands", "frames"]


def schedule(dev):
    if dev:
        data = read(HERE / "segments.json")
        for kind, tags, n in (("smoke", QUICK, 8), ("dev", DEV, 50)):
            for tag in tags:
                for shape in ORDER:
                    for r in data[shape]["cases"]["0"][:n]:
                        yield kind, tag, 0, ("pushobj", shape, 0, *[int(r[k]) for k in KEYS[3:]])
    else:
        for panel in PANELS:
            for tag in ARMS:
                for fit in FITS:
                    for case in cases(panel):
                        yield "test", tag, fit, case


def build(root, dev):
    receipt = read(HERE.parent / "artifacts" / ("orbit-pilots.json" if dev else "orbit-test.json"))[
        "files"
    ]
    expected = parent()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FIELDS)
    files = set()
    for kind, tag, fit, label in schedule(dev):
        _, shape, seed, local, *_ = label
        if local == 0:
            name = "plus" if shape == "+" else shape
            short = Path(kind) / tag / f"{name}_e{seed}_s{fit}.json"
            path = root / short
            key = "results/orbit/" + str(short)
            verify(key not in files and sha(path) == receipt[key]["sha256"], key)
            files.add(key)
            d = read(path)
            rows = d.pop("rows")
            verify(
                d
                == dict(
                    revision=expected["benchmark"],
                    fit=fit,
                    shape=shape,
                    cohort=seed,
                    targets=expected["targets"][shape],
                    kind=kind,
                    tag=tag,
                    replayed=True,
                ),
                "Header",
            )
            verify(len(rows) == (8 if kind == "smoke" else 50), "Experiment size")
        record = rows[local]
        verify([int(record[k]) for k in KEYS[3:]] == list(label[3:]), "Segment")
        verify(record["environment_seed"] == seed * 50 + local + 1, "Reset")
        verify(np.abs(record["commands"]).max() <= 1.0, "Command bounds")
        first = audit(record)
        frames = record["frames"]
        verify(len(frames) == 100 and all(HASH.fullmatch(f) for f in frames), "Frame log")
        h = hashlib.sha256("".join(frames).encode("ascii")).hexdigest()
        w.writerow(
            [
                kind,
                tag,
                fit,
                *label,
                record["start"],
                record["goal"],
                first,
                record["action_sha256"],
                h,
            ]
        )
    verify(files == set(receipt), "Unexpected records")
    return buf.getvalue()


def parse(text, dev):
    stream = csv.DictReader(io.StringIO(text))
    verify(list(stream.fieldnames) == FIELDS, "Schema")
    ref = {}
    if not dev:
        with (HERE / "frozen-first.csv").open() as f:
            ref = {
                (r["shape"], int(r["cohort"]), int(r["local"])): (r["start"], r["goal"])
                for r in csv.DictReader(f)
            }
    group = {}
    for kind, tag, fit, label in schedule(dev):
        row = next(stream)
        verify(list(row.values())[:-5] == list(map(str, [kind, tag, fit, *label])), "Schedule")
        verify(
            all(HASH.fullmatch(row[k]) for k in ("initial", "goal", "commands", "frames")), "Digest"
        )
        key = label[1:4]
        pair = (row["initial"], row["goal"])
        if dev:
            ref.setdefault(key, pair)
        verify(ref[key] == pair, "Different view or destination")
        first = int(row["first"])
        verify(first in range(0, 101, 5), "Checkpoint")
        group.setdefault((kind, tag, fit, label[0]), []).append(first)
    verify(next(stream, None) is None, "Trailing rows")
    return group


def analyze(text, dev):
    data = parse(text, dev)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if dev:
        out = {}
        for (k, tag, _, _), series in data.items():
            by = np.array(series).reshape(4, -1)
            out.setdefault(k, {})[tag] = dict(
                all=summary(series),
                shapes={name: summary(group) for name, group in zip(ORDER, by, strict=True)},
            )
        return dict(sha256=digest, **out)
    check()
    alignment = {}
    command_pairs = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["method"] not in ("rim", "locked"):
            continue
        key = (row["shape"], row["fit"], row["cohort"], row["local"])
        command_pairs.setdefault(key, []).append((row["commands"], row["frames"]))
    for (shape, *_), group in command_pairs.items():
        verify(len(group) == 2, "Paired commands")
        counts = alignment.setdefault(shape, dict(same_actions=0, same_frames=0, trials=0))
        counts["same_actions"] += int(group[0][0] == group[1][0])
        counts["same_frames"] += int(group[0][1] == group[1][1])
        counts["trials"] += 1
    summary0 = {}
    for panel in PANELS:
        units = cases(panel)
        episodes = np.array([row[5] for row in units])
        shapes = np.array([row[1] for row in units])
        first = {tag: np.array([data["test", tag, fit, panel] for fit in FITS]).T for tag in ARMS}
        ref = {}
        with (HERE / "frozen-first.csv").open() as f:
            ref["covered"] = np.array(
                [
                    [int(r[f"first_{k}"]) for k in FITS]
                    for r in csv.DictReader(f)
                    if r["setting"] == panel
                ]
            )
        comparisons = {}
        for tag, old in {**ref, **first}.items():
            if tag == "rim":
                continue
            curve = {}
            for n in (25, 100):
                a = first["rim"]
                x = (a > 0) & (a <= n)
                y = (old > 0) & (old <= n)
                diff = x.astype(float) - y.astype(float)
                d = diff.mean(1)
                stats = clustered(episodes, d[:, None], shapes)[0]
                curve[str(n)] = dict(
                    **stats,
                    trials_won=int((diff > 0).sum()),
                    trials_lost=int((diff < 0).sum()),
                    trials_tied=int((diff == 0).sum()),
                    by_shape={
                        q: dict(
                            gain=int((diff[shapes == q] > 0).sum()),
                            loss=int((diff[shapes == q] < 0).sum()),
                        )
                        for q in np.unique(shapes)
                    },
                )
                if panel == "pushobj":
                    unseen = np.array([not row[7] for row in units])
                    c = clustered(episodes, d[:, None], shapes, keep=unseen)[0]
                    curve[str(n)]["excluding_selection_episodes"] = dict(
                        **c,
                        n=int(unseen.sum()),
                        trials_won=int((diff[unseen] > 0).sum()),
                        trials_lost=int((diff[unseen] < 0).sum()),
                    )
            comparisons[tag] = curve
        summary0[panel] = dict(
            methods={tag: compare(panel, first[tag]) for tag in ARMS}, rim_minus=comparisons
        )
    return dict(sha256=digest, panels=summary0, initial_branch_control=alignment)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("development", "test"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    dev = args.part == "development"
    name = args.part
    text = build(args.root, dev) if args.root else (OUT / (name + ".csv")).read_text()
    stats = analyze(text, dev)
    for suffix, value in (
        (".csv", text),
        (".json", json.dumps(stats, indent=2, allow_nan=False) + "\n"),
    ):
        if args.out:
            verify(args.root, "Require raw traces")
            args.out.mkdir(exist_ok=True, parents=True)
            with (args.out / (name + suffix)).open("x") as f:
                f.write(value)
        else:
            verify((OUT / (name + suffix)).read_text() == value, "Table or summary changed")
    if dev:
        for tag, s in stats["dev"].items():
            print(tag, s["all"]["by_25"], s["all"]["hits"], s["all"]["n"])
    else:
        for k, s in stats["panels"].items():
            print(
                k,
                {a: t["all"]["hits"] for a, t in s["methods"].items()},
                s["rim_minus"]["locked"]["100"],
            )


if __name__ == "__main__":
    main()
