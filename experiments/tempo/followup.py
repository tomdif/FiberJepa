"""Regrade additional exploratory controllers on known development starts.

The wide, deep, repeat and hybrid searches pay for three times as many
forecasts. A backward pass on each of the first 192 candidates also incurs
extra computation in the two slope variants. No model is selected here.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV
from experiments.replication.design import COUNT
from experiments.transfer.design import SEEDS, STEPS
from experiments.transfer.records import read, require, sha

from .development import BASE, cell, inputs, label, pilot
from .travel import distances

EXPANDED = ("deep", "repeat", "wide", "hybrid")
SLOPE = ("slope_raw", "slope_smooth")
FOLDER = Path("benchmarks/tempo/followup")
ARCHIVE = Path("benchmarks/artifacts/tempo-followup.json")


def attempts(root):
    tables = {}
    baselines = {}
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        ["draw", "planner", "fit", "pair", "task", "tempo", "candidate", "first_entry", "travel"]
    )
    for folder in sorted((root / "tempo-next").iterdir()):
        if not folder.is_dir():
            continue
        draw, tag, seed = label(folder)
        if draw not in tables:
            tables[draw] = inputs(draw)
        files = sorted(folder.glob("trial*.npz"))
        require(len(files) == len(tables[draw]), "Truncated configuration")
        for j, (path, (body, rows)) in enumerate(zip(files, tables[draw], strict=True)):
            require(path.name == f"trial{j:02d}.npz", "Missing group")
            rec = cell(path, rows, body, STEPS)
            marker = (draw, seed, j)
            if marker not in baselines:
                ref = root / "tempo-dev" / pilot(draw, BASE, seed) / path.name
                if not ref.exists() and draw == 45038793:
                    ref = root / "tempo-next" / pilot(draw, "tempo", seed) / path.name
                baselines[marker] = cell(ref, rows, body, STEPS)
            old = baselines[marker]
            for key in ("goal", "geometry", "matrix", "estimated"):
                require(np.array_equal(old[key], rec[key]), "Different goal processing")
            require(np.array_equal(old["observation"][:, 0], rec["observation"][:, 0]), "Start")
            travel = distances(rows)[:, 2]
            for i in range(COUNT):
                out.writerow(
                    [
                        draw,
                        tag,
                        seed,
                        j,
                        i,
                        old["hold"][i],
                        rec["hold"][i],
                        rec["first"][i],
                        f"{travel[i]:.6f}",
                    ]
                )
    return stream.getvalue()


def summarize(text):
    groups = {}
    old = {}
    union = {}
    for row in csv.DictReader(io.StringIO(text)):
        draw, tag, fit = int(row["draw"]), row["planner"], int(row["fit"])
        require(draw in dict(DEV) and fit in SEEDS, "Out of development grid")
        key = draw, tag, fit
        case = int(row["pair"]), int(row["task"])
        prev, v, first = [int(row[x]) for x in ("tempo", "candidate", "first_entry")]
        require(all(t == -1 or 10 <= t <= 25 for t in (prev, v)), "First hold")
        require((first == -1 or 1 <= first <= 25) and (v < 0 or 0 < first <= v - 9), "Entry time")
        require(case not in groups.setdefault(key, {}), "Duplicate attempt")
        require(old.setdefault((draw, fit, case), prev) == prev, "Baseline changed")
        groups[key][case] = (prev, v, first, float(row["travel"]))
        if prev == -1 and v > 0:
            union.setdefault((draw, fit), set()).add(case)
    table = io.StringIO()
    out = csv.writer(table, lineterminator="\n")
    out.writerow(
        [
            "draw",
            "planner",
            "fit",
            "forecasts",
            "gradients",
            "attempts",
            "tempo",
            "solved",
            "gains",
            "losses",
            "by22",
            "never_entered",
            "late",
            "lost_hold",
            "travel_ge600_solved",
        ]
    )
    for (draw, tag, fit), data in groups.items():
        require(
            set(data) == {(j, i) for j in range(dict(DEV)[draw]) for i in range(COUNT)},
            "Incomplete panel",
        )
        before, hit, first, travel = np.array(list(data.values())).T
        y = hit > 0
        x = before > 0
        out.writerow(
            [
                draw,
                tag,
                fit,
                1152 if tag in EXPANDED else 384,
                192 if tag in SLOPE else 0,
                len(y),
                x.sum(),
                y.sum(),
                (y & ~x).sum(),
                (x & ~y).sum(),
                (y & (hit <= 22)).sum(),
                (first < 0).sum(),
                (first > 16).sum(),
                ((first > 0) & (first <= 16) & ~y).sum(),
                ((travel >= 600) & y).sum(),
            ]
        )
    return table.getvalue(), dict(
        cells=len(groups),
        attempts=sum(map(len, groups.values())),
        baseline_misses_with_any_repair={f"{k}_{s}": len(a) for (k, s), a in union.items()},
    )


def verify(root=None, out=None):
    if out:
        require(root is not None and not out.exists(), "Use fresh export directory")
    if root is not None:
        text = attempts(root)
    else:
        text = (FOLDER / "cases.csv").read_text()
    summary, report = summarize(text)
    files = {
        "cases.csv": text,
        "runs.csv": summary,
        "summary.json": json.dumps(report, indent=2) + "\n",
    }
    if out is not None:
        out.mkdir(parents=True)
        for name, body in files.items():
            (out / name).write_text(body)
    else:
        for name, body in files.items():
            require((FOLDER / name).read_text() == body, name)
        inventory = read(ARCHIVE)["files"]
        require(
            sum(k.endswith("npz") for k in inventory) * COUNT == report["attempts"], "Inventory"
        )
        if root is not None:
            for name, item in inventory.items():
                if name.startswith("results/"):
                    require(sha(root / Path(name).relative_to("results")) == item["sha256"], name)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    verify(**vars(p.parse_args()))
