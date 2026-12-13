"""Audit privileged forks at two real stages of a completed corner recovery.

The original tests use an RGB feedback loop. Each row here forks a
recorded physical state into multiple short, open-loop commands. We
store the largest threshold reached on each path, including all failures.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import Body
from experiments.transfer.records import read, require, sha

from . import pry, slide_fork
from .corner_panel import FOLDER, PAIRS, TRACES, verify
from .finger_trace import group, load_kernel

ROOT = FOLDER / "forks"
ART = FOLDER.parents[1] / "artifacts"
METHODS = {"pry": pry, "slide": slide_fork}
GAPS = (18, 21, 30)
COLUMNS = ("pair", "start", "first_command", "matching_steps", "peak_categories")
SIZES = {"pry": 2557, "slide": 2189}


def controls(name):
    if name == "pry":
        return pry.MODES, pry.PUSH, pry.SIDE
    return slide_fork.MODES, slide_fork.FORCE, slide_fork.SPEED


def forks(name, base):
    module = METHODS[name]
    specs, _ = verify()
    ref = read(ART / "tempo-corners.json")["files"]
    files = read(ART / f"tempo-{name}.json")["files"]
    expected = {str(module.OUT / f"trial{j:02d}.npz") for j in range(PAIRS)}
    require(set(files) == expected, "Archive completeness")
    parents = []
    for j in range(PAIRS):
        p = TRACES / "clear_s0" / f"trial{j:02d}.npz"
        require(sha(base / p.relative_to("results")) == ref[str(p)]["sha256"], "Original record")
        parents.append(pry.source(base / TRACES.name, j))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for j, (spec, d) in enumerate(zip(specs, parents, strict=True)):
        p = module.OUT / f"trial{j:02d}.npz"
        f = base / p.relative_to("results")
        require(sha(f) == files[str(p)]["sha256"], "Trace hash")
        with np.load(f, allow_pickle=False) as file:
            response = dict(file)
        peak, n = module.audit(Body(**spec["body"]), d, response)
        row, t = module.locate(d)
        levels = (peak[..., None] >= np.asarray(GAPS)).sum(-1)
        jx = t[:, None] + np.arange(module.H)
        u = d["actions"]
        same = (jx < u.shape[1]) & (
            u[row[:, None], jx.clip(max=u.shape[1] - 1)] == u[row, t][:, None]
        ).all(-1)
        length = np.logical_and.accumulate(same, 1).sum(1)
        require(length.sum() == n, "Continuation length")
        for i, k in enumerate(row):
            writer.writerow([j, k, t[i] + 1, length[i], "".join(map(str, levels[i]))])
    return stream.getvalue()


def verify_phase(base):
    verify(weights=True)
    parents = [pry.source(base / TRACES.name, j) for j in range(PAIRS)]
    log = group(parents, load_kernel())
    for name, stage in (("pry", 4), ("slide", 2)):
        for r, d in zip(log, parents, strict=True):
            row, t = METHODS[name].locate(d)
            active = r["phase"] == stage
            require(
                np.array_equal(np.where(active.any(1))[0], row)
                and np.array_equal(active.argmax(1)[row], t),
                "Wrong phase",
            )
    print(
        "Phase checks",
        len(log),
        "max action difference",
        float(max(r["difference"].max() for r in log)),
    )


def table(name, data):
    module = METHODS[name]
    labels = {
        (int(x["pair"]), int(x["start"])): int(x["hold"])
        for x in csv.DictReader(io.StringIO((FOLDER / "test.csv").read_text()))
        if x["fit"] == "0" and x["policy"] == "clear"
    }
    require(len(labels) == 2560, "Source count")
    reader = csv.reader(io.StringIO(data))
    require(tuple(next(reader)) == COLUMNS, "Fields")
    indices = []
    steps = []
    mask = []
    for row in reader:
        j, i, first, match = map(int, row[:4])
        require(
            len(row) == 5
            and (j, i) in labels
            and 1 <= first <= 80
            and 1 <= match <= min(81 - first, module.H),
            "Index or length",
        )
        require(len(row[4]) == module.N and set(row[4]) <= set("0123"), "Threshold values")
        indices.append((j, i))
        steps.append(match)
        mask.append(np.frombuffer(row[4].encode("ascii"), dtype=np.uint8) - 48)
    require(sorted(set(indices)) == indices and len(indices) == SIZES[name], "Records")
    levels = np.stack(mask)
    same = levels[:, module.BASE] == 3
    missed = np.array([labels[r] < 0 for r in indices])
    pair = np.array([j for j, _ in indices])
    require(set(pair) == set(range(PAIRS)), "Pair count")
    parts = controls(name)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "index",
            "mode",
            "normal",
            "lateral",
            "gap18",
            "gap21",
            "gap30",
            "won",
            "lost",
            "on_misses",
            "on_pair40",
        ]
    )
    flags = levels == 3
    total = flags.sum(0)
    for col in range(module.N):
        tag, f, v = [a[k] for a, k in zip(parts, np.unravel_index(col, module.LAYOUT), strict=True)]
        yes = flags[:, col]
        writer.writerow(
            [
                col,
                tag,
                f,
                v,
                (levels[:, col] >= 1).sum(),
                (levels[:, col] >= 2).sum(),
                total[col],
                (yes & ~same).sum(),
                (same & ~yes).sum(),
                yes[missed].sum(),
                yes[pair == 40].sum(),
            ]
        )

    def counts(keep):
        levels_now = levels[keep]

        def one(grade):
            h = levels_now >= grade
            cnt = h.sum(0)
            return dict(
                repeat=int(cnt[module.BASE]),
                best=int(cnt.max()),
                best_indices=np.flatnonzero(cnt == cnt.max()).tolist(),
                any=int(h.any(1).sum()),
                global_gap30_choice=int((h[:, total.argmax()]).sum()),
            )

        return dict(n=int(keep.sum()), thresholds={str(k): one(i) for i, k in enumerate(GAPS, 1)})

    summary = dict(
        horizon=module.H,
        variants=module.N,
        repeat_index=module.BASE,
        matching_steps=sum(steps),
        missing=2560 - len(indices),
        trials=len(indices) * module.N,
        all=counts(np.ones(len(indices), bool)),
        missed_at_80=counts(missed),
        pair40=counts(pair == 40),
    )
    return stream.getvalue(), summary


def run(name, base=None, write=False):
    path = ROOT / f"{name}-responses.csv"
    require(not write or base is not None, "Rebuild only from exact records")
    source = forks(name, base) if base is not None else path.read_text()
    rows, summary = table(name, source)
    record = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    for p, raw in (
        (path, source),
        (ROOT / f"{name}-controls.csv", rows),
        (ROOT / f"{name}.json", record),
    ):
        if write:
            with p.open("x") as f:
                f.write(raw)
        else:
            require(p.read_text() == raw, p)
    print(
        name,
        summary["trials"],
        "forks",
        summary["matching_steps"],
        "matching commands",
        summary["all"]["thresholds"]["30"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", nargs="+", choices=list(METHODS))
    cli.add_argument("--traces", type=Path)
    cli.add_argument("--phase", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.phase:
        require(args.traces is not None, "Missing traces")
        verify_phase(args.traces)
    for k in args.name:
        run(k, args.traces, args.write)
