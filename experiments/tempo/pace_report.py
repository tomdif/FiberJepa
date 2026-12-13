"""Reproduce the timing curves on both development draws, including regressions."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body, generate
from experiments.transfer.records import read, require, sha

from .development import OUTPUT, pilot
from .fallback import LEVELS
from .pacing import CAPS, FIXED, STEPS
from .statistics import grade

OUT = OUTPUT.parent / "pacing"
BASE = "recovery16"
COLS = ("draw", "policy", "pair", "start", "entry", "hold", "different_at")
DRAWS = {
    572923: (28, [*FIXED, *LEVELS]),
    33460029: (24, [BASE, "twentyone", *LEVELS]),
}


def altered(ref, seq):
    change = np.any(ref != seq, -1)
    return np.where(change.any(1), change.argmax(1) + 1, -1)


def render(root):
    expected = read(OUT.parents[1] / "artifacts/tempo-pace.json")["files"]
    files = set()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLS)
    for draw, (n, tags) in DRAWS.items():
        specs, tasks = generate(draw, n)
        for j, (s, cases) in enumerate(zip(specs, tasks, strict=True)):
            body = Body(**s["body"])
            for label in tags:
                rel = Path("tempo-pace") / pilot(draw, label) / f"trial{j:02d}.npz"
                name = "results/" + str(rel)
                require(sha(root / rel) == expected[name]["sha256"], name)
                files.add(name)
                with np.load(root / rel, allow_pickle=False) as fp:
                    data = dict(fp)
                require(all(np.isfinite(x).all() for x in data.values()), "Nonfinite record")
                a = data["actions"]
                require(a.shape == (COUNT, STEPS, 2) and np.abs(a).max() <= 1, "Actions")
                require(data["pose"].shape == (COUNT, STEPS, 3), "Course")
                first, end = grade(cases, body, data["pose"])
                require(
                    np.array_equal(first, data["first"]) and np.array_equal(end, data["hold"]),
                    "Events",
                )
                if label == BASE:
                    ref = data
                for k in ("goal", "geometry", "matrix", "estimated"):
                    require(np.array_equal(data[k], ref[k]), "Initial conditions")
                diff = altered(ref["actions"], a)
                for k in range(COUNT):
                    writer.writerow([draw, label, j, k, first[k], end[k], diff[k]])
    require(files == set(expected), "Missing or extra files")
    return buf.getvalue()


def count(ref, f):
    out = {}
    for t in CAPS:
        a = (ref > 0) & (ref <= t)
        b = (f > 0) & (f <= t)
        out[str(t)] = dict(solved=int(b.sum()), gain=int((b & ~a).sum()), loss=int((~b & a).sum()))
    return out


def summary(text):
    stream = csv.DictReader(io.StringIO(text))
    require(tuple(stream.fieldnames) == COLS, "Incorrect header")
    rows = list(stream)
    panels = {}
    joint = {}
    changed = {}
    for draw, (n, tags) in DRAWS.items():
        rows_draw = [r for r in rows if int(r["draw"]) == draw]
        require(len(rows_draw) == n * COUNT * len(tags), "Attempt count")
        by = {}
        for tag in tags:
            valid = [r for r in rows_draw if r["policy"] == tag]
            values = np.array([[int(r[k]) for k in COLS[2:]] for r in valid])
            require(
                np.array_equal(values[:, :2], np.indices((n, COUNT)).reshape(2, -1).T),
                "Identity",
            )
            a, end, diff = values[:, 2:].T
            require(np.all((a == -1) | ((a > 0) & (a <= STEPS))), "Entry")
            require(np.all((end == -1) | ((a > 0) & (end >= a + 9) & (end <= STEPS))), "Early hold")
            require(np.all((diff == -1) | ((diff > 0) & (diff <= STEPS))), "Invalid difference")
            if tag == BASE:
                ref, first = end, a
                require(np.all(diff == -1), "Changed reference")
            if tag == "control":
                require(
                    np.array_equal(ref, end)
                    and np.array_equal(first, a)
                    and np.all((diff == -1) | (diff >= 22)),
                    "Invalid parity check",
                )
            by[tag] = count(ref, end)
            joint.setdefault(tag, []).append(end)
            changed[f"{draw}/{tag}"] = int((diff > 0).sum())
        panels[str(draw)] = by
    total = sum(n * COUNT * len(tags) for n, tags in DRAWS.values())
    require(len(rows) == total, "Unrecognized draw")
    combined = {
        tag: count(np.concatenate(joint[BASE]), np.concatenate(ends))
        for tag, ends in joint.items()
        if len(ends) == len(DRAWS)
    }
    return dict(
        trials=len(rows),
        draws=panels,
        pairs_pooled=combined,
        changes=changed,
    )


def validate(root=None, out=None):
    text = render(root) if root is not None else (OUT / "attempts.csv").read_text()
    info = summary(text)
    if out is not None:
        require(root is not None and not out.exists(), "Use full traces and a new destination")
        out.mkdir(parents=True)
        (out / "attempts.csv").write_text(text)
        (out / "pacing.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    else:
        require(
            text == (OUT / "attempts.csv").read_text() and info == read(OUT / "pacing.json"),
            "Changed results",
        )
    print(
        "Pacing",
        info["trials"],
        "attempts. By 30 on shared policies",
        {tag: v["30"]["solved"] for tag, v in info["pairs_pooled"].items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    validate(**vars(p.parse_args()))
