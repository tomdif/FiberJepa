"""Audit hindsight commands in the familiar first draw.

Keep all 132 failures in the denominator. Recompute grades on the CPU
from poses stored after each command. Full state replay needs Warp.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, errors
from experiments.transfer.design import ANGLE, HOLD, POSITION, STEPS
from experiments.transfer.records import read, require, sha

from .boundary import END, archive
from .development import BASE, CANDIDATE, DRAW, OUTPUT, inputs, load, pilot
from .statistics import grade
from .travel import distances

OUT = OUTPUT.parent / "boundary"
KEYS = (
    "pair",
    "task",
    "travel",
    "prior_rgb",
    "prior_any",
    "budget_searched",
    "hold",
    "resumed_hold",
    "baseline_gap",
    "search_gap",
    "baseline_contact",
    "search_contact",
)
LAST = END + HOLD - 1
BUDGETS = tuple(range(STEPS, LAST + 1))


def closest(cases, body, q):
    """Smallest tolerance multiplier allowing a complete ten-frame hold."""
    d, a = errors(cases, body, q)
    gap = np.maximum(d / POSITION, a / ANGLE)
    return np.lib.stride_tricks.sliding_window_view(gap, HOLD, axis=1).max(-1).min(1)


def movement(cases, body, pose):
    """First command after which the pose changes appreciably, a proxy for contact."""
    d, a = errors(cases[:, ::-1], body, pose)
    moved = (d > 0.5) | (a > 0.01)
    return np.where(moved.any(1), 1 + moved.argmax(1), -1)


def audit_trace(body, cases, rec):
    n = len(cases)
    shape = (n, len(BUDGETS))
    require(rec["tried"].shape == shape and rec["tried"].dtype == bool, "Horizon register")
    for k, w in [("actions", 2), ("pose", 3)]:
        a = rec[k]
        require(a.shape == (*shape, LAST, w) and np.isfinite(a).all(), "Invalid " + k)
        if k == "actions":
            require(np.max(np.abs(a)) <= 1.0, "Command outside bounds")
    active = np.ones(n, bool)
    ends = np.full(n, -1, int)
    horizon = np.zeros(n, int)
    for k, h in enumerate(BUDGETS):
        require(np.array_equal(active, rec["tried"][:, k]), "Skipped or repeated search")
        for key in ("first", "hold"):
            require((rec[key][~active, k] == -1).all(), "Spurious score")
        for key in ("actions", "pose"):
            require(
                (rec[key][~active, k] == 0).all() and (rec[key][:, k, h:] == 0).all(), "Padding"
            )
        if not active.any():
            continue
        data = rec["pose"][active, k, :h]
        first, end = grade(cases[active], body, data)
        require(
            np.array_equal(first, rec["first"][active, k])
            and np.array_equal(end, rec["hold"][active, k]),
            "Regrading",
        )
        horizon[active] = h
        ends[active] = end
        active = ends < 0
    require(np.all(rec["hold"][rec["prior"], 0] > 0), "Prior solution lost")
    return horizon, ends


def export(root):
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(KEYS)
    for j, (body, tasks) in enumerate(inputs(DRAW)):
        name = f"trial{j:02d}.npz"
        base = load(root / "tempo-dev" / pilot(DRAW, BASE) / name)
        ids, _, rgb, prior, known = archive(root, j)
        extended = load(root / "tempo-recovery" / "resume" / pilot(DRAW, CANDIDATE) / name)
        require(
            np.array_equal(base["actions"], extended["actions"][:, :STEPS]),
            "Resume changed strict commands",
        )
        require(
            np.array_equal(base["pose"], extended["pose"][:, :STEPS]), "Resume changed strict poses"
        )
        cases = tasks[ids]
        _, resume = grade(cases, body, extended["pose"][ids])
        require(np.array_equal(resume, extended["hold"][ids]), "Resume labels")
        rec = load(root / "tempo-boundary" / name)
        require(
            np.array_equal(ids, rec["ids"])
            and np.array_equal(rgb, rec["rgb"])
            and np.array_equal(prior, rec["prior"]),
            "Earlier searches",
        )
        require(np.array_equal(known[prior], rec["actions"][prior, 0, :STEPS]), "Prior controls")
        horizon, ends = audit_trace(body, cases, rec)
        travel = distances(cases)[:, -1]
        previous = base["pose"][ids]
        now = rec["pose"][:, 0, :STEPS]
        for row in zip(
            ids,
            travel,
            rgb,
            prior,
            horizon,
            ends,
            resume,
            closest(cases, body, previous),
            closest(cases, body, now),
            movement(cases, body, previous),
            movement(cases, body, now),
            strict=True,
        ):
            out.writerow(
                [j, *[(f"{v:.9f}" if k in (1, 7, 8) else int(v)) for k, v in enumerate(row)]]
            )
    return stream.getvalue()


def summarize(table):
    reader = csv.DictReader(io.StringIO(table))
    require(tuple(reader.fieldnames) == KEYS, "Unexpected columns")
    rows = list(reader)
    with (OUTPUT / "travel.csv").open() as f:
        external = [r for r in csv.DictReader(f) if int(r["draw"]) == DRAW]
    expected = [r for r in external if r["hit_0"] == "0"]
    require(
        len(expected) == len(rows) == 132 and len(external) == 28 * COUNT,
        "Missing development starts",
    )
    for a, b in zip(rows, expected, strict=True):
        require(
            all(a[k] == b[k] for k in ("pair", "task"))
            and abs(float(a["travel"]) - float(b["total"])) < 1.0e-6,
            "Wrong puzzle",
        )

    def col(k, dtype=int):
        return np.array([r[k] for r in rows], dtype=dtype)

    rgb, prior, h, hold, resume = [col(k) for k in KEYS[3:8]]
    base_gap, search_gap = col("baseline_gap", float), col("search_gap", float)
    require(
        np.isin(rgb, [0, 1]).all() and np.isin(prior, [0, 1]).all() and (rgb <= prior).all(),
        "Bad flags",
    )
    require(
        np.isin(h, BUDGETS).all()
        and np.all((hold >= HOLD) & (hold <= h) | (hold == -1) & (h == LAST)),
        "Horizon",
    )
    require(np.all((resume == -1) | ((resume > STEPS) & (resume <= 100))), "Resume budget")
    require(
        np.all(np.isfinite(base_gap + search_gap))
        and (base_gap > 1).all()
        and (search_gap >= 0).all(),
        "Gap",
    )
    require(np.array_equal(search_gap <= 1, (hold > 0) & (h == STEPS)), "Initial solution")
    require(np.all((prior == 0) | (search_gap <= 1)), "Missing known path")
    for key in KEYS[-2:]:
        require(np.isin(col(key), [-1, *range(1, STEPS + 1)]).all(), "First movement")

    travel = col("travel", float)
    observed = np.where(hold > 0, hold, 999)
    resumed = np.where(resume > 0, resume, 999)
    union = np.minimum(observed, resumed)

    def describe(mask):
        return dict(
            n=int(mask.sum()),
            prior_rgb=int(rgb[mask].sum()),
            prior_sim_or_rgb=int(prior[mask].sum()),
            strict_search=int((search_gap[mask] <= 1).sum()),
            strict_search_or_later=int((observed[mask] <= STEPS).sum()),
            median_gap_before=round(float(np.median(base_gap[mask])), 5),
            median_gap_after=round(float(np.median(search_gap[mask])), 5),
            within_10_percent_after=int((search_gap[mask] <= 1.1).sum()),
        )

    out = describe(np.ones(len(hold), bool))
    out["distinct_original_starts"] = len(external)
    out["original_holds"] = len(external) - len(rows)
    out["earlier_strict_hold_with_longer_search"] = int(((observed <= STEPS) & (h > STEPS)).sum())
    out["by_budget"] = {
        str(b): dict(
            search=int((observed <= b).sum()),
            resume=int((resumed <= b).sum()),
            either=int((union <= b).sum()),
            tried=int((h >= b).sum()),
        )
        for b in BUDGETS
    }
    out["travel"] = {
        str(k): describe((travel >= k) & (travel < v))
        for k, v in [(0, 500), (500, 600), (600, 650), (650, 1000)]
        if ((travel >= k) & (travel < v)).any()
    }
    return out


def validate(root=None, out=None):
    if out is not None:
        require(
            root is not None and not out.exists(), "Export requires full traces and a new directory"
        )
    table = (OUT / "misses.csv").read_text() if root is None else export(root)
    info = summarize(table)
    stats = json.dumps(info, indent=2, allow_nan=False) + "\n"
    if out is not None:
        out.mkdir(parents=True)
        (out / "misses.csv").write_text(table)
        (out / "results.json").write_text(stats)
    else:
        require(
            table == (OUT / "misses.csv").read_text()
            and stats == (OUT / "results.json").read_text(),
            "Different results",
        )
        paths = read(OUT.parents[1] / "artifacts/tempo-boundary.json")["files"]
        require(
            sorted(paths) == [f"results/tempo-boundary/trial{j:02d}.npz" for j in range(28)],
            "Inventory",
        )
        if root is not None:
            for name, q in paths.items():
                require(sha(root / Path(name).relative_to("results")) == q["sha256"], name)
    print({k: v for k, v in info.items() if k not in ("by_budget", "travel")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    validate(**vars(cli.parse_args()))
