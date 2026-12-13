"""Measure first wall clearance, contact phase and handoff in the isolated RGB rule."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body
from experiments.transfer.records import read, require, sha

from .corner_panel import FOLDER, PAIRS, verify
from .corner_report import first, hits
from .corner_set import clearance
from .gap_probe import HORIZON, OPTIONS, ROOT, times, validate

OUT = FOLDER / "gap"
LEDGER = FOLDER.parents[1] / "artifacts"
HEADER = ("policy", "pair", "start", "clear", "near", "slide", "pry", "active", "handoff", "at_end")
CAPS = (16, 25, 40, 60)
NEAR = 11.5 * 512 / 224


def extract(body, data):
    """The smaller mark is an image-scale reference, not the controller's estimate."""
    validate(data)
    n = len(OPTIONS) * COUNT
    d = clearance(body, data["pose"]).reshape(n, HORIZON)
    t = times(body, data["pose"]).ravel()
    phase = data["phase"][..., 0].reshape(n, HORIZON)
    used = phase != 0
    off = first(used[:, :-1] & ~used[:, 1:])
    return np.column_stack(
        (
            t,
            first(d >= NEAR),
            first(phase == 2),
            first(phase == 4),
            used.sum(1),
            np.where(off > 0, off + 1, -1),
            (d[:, -1] >= 30).astype(int),
        )
    ).reshape(len(OPTIONS), COUNT, -1)


def collect(root):
    ledger = read(LEDGER / "tempo-gap.json")["files"]
    settings, _ = verify()
    records = io.StringIO()
    writer = csv.writer(records, lineterminator="\n")
    writer.writerow(HEADER)
    seen = set()
    for j, spec in enumerate(settings):
        path = root / ROOT.name / f"trial{j:02}.npz"
        key = f"results/{ROOT.name}/{path.name}"
        require(key not in seen and sha(path) == ledger[key]["sha256"], "Probe identity")
        seen.add(key)
        with np.load(path, allow_pickle=False) as file:
            data = dict(file)
        values = extract(Body(**spec["body"]), data)
        for k, name in enumerate(OPTIONS):
            for i, z in enumerate(values[k]):
                writer.writerow((name, j, i, *z))
    require(set(ledger) == seen, "Archive coverage")
    return records.getvalue()


def valid_time(t, end=HORIZON):
    return (t == -1) | ((t >= 1) & (t <= end))


def check(values):
    t, near, slide, pry, active, off, last = np.moveaxis(values, -1, 0)
    require(all(valid_time(k).all() for k in (t, near, slide, pry, off)), "Event range")
    require(((t < 0) | ((near > 0) & (near <= t))).all(), "Nested gap thresholds")
    require(((active >= 0) & (active <= HORIZON)).all(), "Activity count")
    require(((off == -1) | ((off > 1) & (active > 0) & (active < HORIZON))).all(), "Handoff")
    require(((active > 0) | ((slide < 0) & (pry < 0))).all(), "Missing movement")
    require(((last == 0) | ((last == 1) & (t > 0))).all(), "Final clearance")


def table_rows(records, header, groups, tags):
    """Reject reordered, duplicate, missing and surplus rows, including a wrong starting pair."""
    reader = csv.reader(io.StringIO(records))
    require(tuple(next(reader, [])) == header, "Header")
    out = {tag: np.empty((len(groups), COUNT, len(header) - 3), dtype=np.int64) for tag in tags}
    for p, j in enumerate(groups):
        for tag in tags:
            for i in range(COUNT):
                row = next(reader, None)
                require(
                    row and len(row) == len(header) and row[:3] == [tag, str(j), str(i)],
                    "Row identity",
                )
                out[tag][p, i] = [int(k) for k in row[3:]]
    require(next(reader, None) is None, "Extra rows")
    return out


def paired(test, ref):
    diff = test.astype(np.int64) - ref.astype(np.int64)
    counts = diff.sum(axis=1)
    return {
        "n": int(test.sum()),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "pairs_up": int((counts > 0).sum()),
        "pairs_down": int((counts < 0).sum()),
    }


def summarize(records):
    rows = table_rows(records, HEADER, range(PAIRS), OPTIONS)
    baseline = rows["clear"][..., 0]
    arms = {}
    for name, v in rows.items():
        check(v)
        clear, near, slide, pry, active, off, last = np.moveaxis(v, -1, 0)
        arms[name] = {
            "by": {str(k): paired(hits(clear, k), hits(baseline, k)) for k in CAPS},
            "near": int((near > 0).sum()),
            "final": int(last.sum()),
            "ever_active": int((active > 0).sum()),
            "slide": int((slide > 0).sum()),
            "pry": int((pry > 0).sum()),
            "handed_off": int((off > 0).sum()),
            "off_before_clear": int(((off > 0) & ((clear < 0) | (off < clear))).sum()),
            "per_pair": (clear > 0).sum(1).tolist(),
        }
    return dict(
        sha256=hashlib.sha256(records.encode()).hexdigest(),
        rows=len(OPTIONS) * PAIRS * COUNT,
        starts=PAIRS * COUNT,
        arms=arms,
    )


def audit(folder, args, gather, report):
    file, stats = folder / "cases.csv", folder / "summary.json"
    if args.write:
        require(args.root is not None, "Generate from full traces")
    records = file.read_text() if args.root is None else gather(args.root)
    result = report(records)
    if args.write:
        folder.mkdir(parents=True, exist_ok=True)
        file.write_text(records)
        stats.write_text(json.dumps(result, indent=2) + "\n")
    require(records == file.read_text() and result == read(stats), "Changed results")
    return result


def params(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    summary = audit(OUT, params(__doc__), collect, summarize)
    for tag, stat in summary["arms"].items():
        print(
            tag,
            *(stat["by"][str(k)]["n"] for k in CAPS),
            stat["near"],
            stat["final"],
            stat["off_before_clear"],
        )
