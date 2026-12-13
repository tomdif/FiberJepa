"""Paired changes after replacing only the first search on development starts."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, errors
from experiments.transfer.design import ANGLE, POSITION, planar
from experiments.transfer.records import read, require, sha, write

from .development import inputs, load, pilot
from .extra_report import ART, OUT, check
from .grace import DRAWS
from .pacing import STEPS

HERE = OUT / "opening"
ARMS = ("none", "one")
EVENTS = ("move2", "move5", "move10", "entry", "hold", "outside16")
HEADER = ["draw", "pair", "start", "command_change"] + [
    f"{tag}_{k}" for tag in ARMS for k in EVENTS
]


def times(d, cases, body):
    pose = d["pose"].astype(float)
    c = pose[..., :2] + planar(body.com, pose[..., 2])
    motion = np.linalg.norm(c - cases[:, 0:1, 2:4], axis=-1)
    position, angle = errors(cases, body, pose)
    status = (position[:, 15] > POSITION).astype(int) + 2 * (angle[:, 15] > ANGLE)

    def first(level):
        moved = motion > level
        return np.where(moved.any(1), moved.argmax(1) + 1, -1)

    return np.stack([first(2), first(5), first(10), d["first"], d["hold"], status], 1)


def compile_rows(root):
    idx = read(ART / "tempo-opening.json")["files"]
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(HEADER)
    for draw in DRAWS:
        for j, (body, cases) in enumerate(inputs(draw)):
            rows = []
            for tag in ARMS:
                f = Path("tempo-opening") / pilot(draw, tag) / f"trial{j:02d}.npz"
                require(sha(root / f) == idx["results/" + str(f)]["sha256"], "Archive hash")
                d = load(root / f)
                if tag == "none":
                    original = d
                check(d, cases, body, STEPS, original)
                rows.append(times(d, cases, body))
            delta = (original["actions"][:, 0] - d["actions"][:, 0]).astype(float)
            for i, amount in enumerate(np.linalg.norm(delta, axis=1)):
                writer.writerow([draw, j, i, round(float(amount), 9), *rows[0][i], *rows[1][i]])
    return table.getvalue()


def counts(a, b):
    """Direction relative to the original search. -1 denotes right censoring at 40."""
    old, new = np.where(a < 0, STEPS + 1, a), np.where(b < 0, STEPS + 1, b)
    change = new - old
    return dict(
        earlier=int((change < 0).sum()),
        same=int((change == 0).sum()),
        later=int((change > 0).sum()),
        both_censored=int(((a < 0) & (b < 0)).sum()),
        one_apart=int(((abs(change) == 1) & (a > 0) & (b > 0)).sum()),
    )


def breakdown(rows):
    base, new = rows[:, 0], rows[:, 1]
    before, after = [(x[:, 4] > 0) & (x[:, 4] <= 25) for x in (base, new)]
    result = dict(
        attempts=len(rows),
        base=int(before.sum()),
        one=int(after.sum()),
        base_at_25_exactly=int((base[:, 4] == 25).sum()),
        base_misses_after_entry_by_16=int(
            ((~before) & (base[:, 3] > 0) & (base[:, 3] <= 16)).sum()
        ),
    )

    for label, mask, missed in (("gains", after & ~before, base), ("losses", before & ~after, new)):
        info = {name: counts(base[mask, i], new[mask, i]) for i, name in enumerate(EVENTS[:4])}
        codes = missed[mask, 5]
        info["outside16"] = np.bincount(codes, minlength=4).tolist()
        info["size"] = len(codes)
        result[label] = info
    return result


def summarize(text):
    reader = csv.reader(io.StringIO(text))
    require(next(reader) == HEADER, "Header")
    results = {}
    allrows = []
    with (HERE / "cases.csv").open() as f:
        published = {
            (int(r["draw"]), int(r["pair"]), int(r["start"]), r["policy"]): tuple(
                int(r[k]) for k in ("first", "hold", "tempo")
            )
            for r in csv.DictReader(f)
            if r["policy"] in ARMS
        }
    for draw in DRAWS:
        rows = []
        for j in range(dict(DEV)[draw]):
            for i in range(COUNT):
                r = next(reader)
                require(list(map(int, r[:3])) == [draw, j, i] and len(r) == len(HEADER), "Order")
                require(0 <= float(r[3]) <= 2.829, "Command norm")
                metrics = np.array(r[4:], dtype=int).reshape(2, -1)
                for tag, row in zip(ARMS, metrics, strict=True):
                    t = np.where(row[:5] < 0, STEPS + 1, row[:5])
                    require(
                        ((row[:5] == -1) | ((row[:5] >= 1) & (row[:5] <= STEPS))).all(), "Event"
                    )
                    require(t[0] <= t[1] <= t[2] and 0 <= row[5] <= 3, "Movement order or status")
                    entry, hold, ref = published.pop((draw, j, i, tag))
                    require((row[3], row[4]) == (entry, hold), "Changed events")
                    if tag == "none":
                        require(ref == (hold if hold <= 25 else -1), "Baseline parity")
                    if 0 < hold <= 25:
                        require(row[5] == 0 or hold < 16, "Hold does not cover step 16")
                rows.append(metrics)
        results[str(draw)] = breakdown(np.stack(rows))
        allrows.extend(rows)
    require(next(reader, None) is None and not published, "Coverage")
    results["combined"] = breakdown(np.stack(allrows))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    csvfile = HERE / "progress.csv"
    report = HERE / "progress.json"
    table = compile_rows(args.root) if args.root else csvfile.read_text()
    result = summarize(table)
    if args.write:
        require(args.root is not None, "Recompute trajectories before writing")
        require(not report.exists() and not csvfile.exists(), "Choose a fresh output location")
        with csvfile.open("x") as out:
            out.write(table)
        write(report, result)
    require(table == csvfile.read_text() and result == read(report), "Opening results")
    for key, record in result.items():
        print(
            key, record["base"], record["one"], record["gains"]["move2"], record["losses"]["move2"]
        )
