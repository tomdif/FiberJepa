"""Regrade development studies on the same starts, before or after move 16."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV
from experiments.replication.design import COUNT
from experiments.transfer.records import read, require, sha

from .backup import CONDITIONS
from .brake import RULES
from .development import BASE, OUTPUT, inputs, load, pilot
from .diversity import TRIALS as DIVERSITY
from .echo_trial import TRIALS as ECHO
from .fractional_trial import TRIALS as FRACTIONAL
from .goalset import TRIALS as GOALSET
from .grace import AFTER, DRAWS
from .knot_trial import TRIALS as KNOTS
from .lookahead import TRIALS as LOOKAHEAD
from .opening import TRIALS as OPENING
from .pace_report import BASE as RECOVERY
from .pace_report import altered, count
from .pacing import STEPS
from .rail import TRIALS as RAIL
from .rally_trial import TRIALS as RALLY
from .secant import TRIALS as SECANT
from .select_trial import TRIALS as SELECT
from .statistics import grade
from .swivel_trial import TRIALS as SWIVEL
from .travel import distances

OUT = OUTPUT.parent
ART = OUT.parent / "artifacts"
TAGS = {
    "rail": {draw: tuple(RAIL) for draw in DRAWS},
    "secant": {draw: tuple(SECANT) for draw in DRAWS},
    "goalset": {draw: tuple(GOALSET) for draw in DRAWS},
    "echo": {draw: tuple(ECHO) for draw in DRAWS},
    "diversity": {draw: tuple(DIVERSITY) for draw in DRAWS},
    "lookahead": {draw: tuple(LOOKAHEAD) for draw in DRAWS},
    "knots": {draw: tuple(KNOTS) for draw in DRAWS},
    "fractional": {draw: tuple(FRACTIONAL) for draw in DRAWS},
    "swivel": {draw: tuple(SWIVEL) for draw in DRAWS},
    "opening": {draw: tuple(OPENING) for draw in DRAWS},
    "select": {draw: tuple(SELECT) for draw in DRAWS},
    "rally": {draw: tuple(RALLY) for draw in DRAWS},
    "grace": {draw: tuple(AFTER) for draw in DRAWS},
    "brake": {draw: tuple(RULES) for draw in DRAWS},
    "backup": {draw: tuple(CONDITIONS) for draw in DRAWS},
    "impact": {
        DRAWS[0]: ("tempo", "impact", "mix", "far", "ahead", "long", "fast"),
        DRAWS[1]: ("tempo", "mix", "long"),
    },
}
COLUMNS = (
    "draw",
    "pair",
    "start",
    "policy",
    "travel",
    "tempo",
    "recovery",
    "first",
    "hold",
    "changed_by25",
)
EDGES = (0, 400, 500, 600, 650)


def check(d, cases, body, length, reference, *, sensor_change=False):
    u = d["actions"]
    require(u.shape == (COUNT, length, 2) and np.abs(u).max() <= 1.0, "Commands")
    require(d["pose"].shape == (COUNT, length, 3), "Object poses")
    require(all(np.isfinite(q).all() for q in d.values()), "Nonfinite value")
    if sensor_change:
        require(d["goal"].shape == reference["goal"].shape, "Goal embedding shape")
        require(
            np.allclose(np.linalg.norm(d["goal"][:, 4:6], axis=-1), 1.0, atol=1.0e-5), "Direction"
        )
    else:
        require(np.array_equal(d["goal"], reference["goal"]), "Different goal")
    for key in ("geometry", "matrix", "estimated"):
        require(np.array_equal(d[key], reference[key]), "Different initial observation")
    first, hold = grade(cases, body, d["pose"])
    require(np.array_equal(d["first"], first) and np.array_equal(d["hold"], hold), "Wrong score")
    return first, hold


def render(kind, root):
    release = "tempo-" + kind
    index = {
        key: read(ART / (key + ".json"))["files"]
        for key in ("tempo-development", "tempo-pace", release)
    }
    used = set()

    def get(bundle, folder, name):
        path = Path(folder) / pilot(draw, name) / f"trial{j:02d}.npz"
        key = "results/" + str(path)
        require(sha(root / path) == index[bundle][key]["sha256"], key)
        if bundle == release:
            used.add(key)
        return load(root / path)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    for draw, tags in TAGS[kind].items():
        for j, (body, cases) in enumerate(inputs(draw)):
            base = get("tempo-development", "tempo-dev", BASE)
            rec = get("tempo-pace", "tempo-pace", RECOVERY)
            _, original = check(base, cases, body, 25, base)
            _, recovered = check(rec, cases, body, STEPS, base)
            travel = distances(cases)[..., 2]
            for tag in tags:
                d = get(release, release, tag)
                first, hold = check(
                    d,
                    cases,
                    body,
                    STEPS,
                    base,
                    sensor_change=kind == "fractional" and tag != "baseline",
                )
                changed = altered(base["actions"], d["actions"][:, :25])
                for i in range(COUNT):
                    writer.writerow(
                        [
                            draw,
                            j,
                            i,
                            tag,
                            round(float(travel[i]), 5),
                            original[i],
                            recovered[i],
                            first[i],
                            hold[i],
                            changed[i],
                        ]
                    )
    require(
        used == {k for k in index[release] if k.startswith("results/")},
        "Unexpected archive records",
    )
    return buf.getvalue()


def stats(vals):
    travel, base, rec, first, hold, changed = vals.T
    stats = dict(
        attempts=len(vals),
        at25_vs_tempo=count(base, hold)["25"],
        changed_before_17=int(((changed > 0) & (changed < 17)).sum()),
        changed_at25=int((changed > 0).sum()),
        changed_on_tempo_hits=int(((base > 0) & (changed > 0)).sum()),
        never_entered=int((first < 0).sum()),
        curve_vs_recovery=count(rec, hold),
        by_travel={},
    )
    for j, left in enumerate(EDGES):
        mask = np.digitize(travel, EDGES) == j + 1
        stats["by_travel"][str(left)] = dict(
            n=int(mask.sum()), **count(base[mask], hold[mask])["25"]
        )
    return stats


def summarize(kind, text):
    reader = csv.DictReader(io.StringIO(text))
    require(tuple(reader.fieldnames) == COLUMNS, "Bad header")
    it = iter(reader)
    panels = {}
    all_values = {}
    for draw, tags in TAGS[kind].items():
        rows = {t: [] for t in tags}
        for j in range(dict(DEV)[draw]):
            pattern = None
            for tag in tags:
                prior = []
                for i in range(COUNT):
                    r = next(it)
                    require(
                        tuple(r[k] for k in COLUMNS[:4]) == (str(draw), str(j), str(i), tag),
                        "Schedule",
                    )
                    travel = float(r["travel"])
                    a, b, f, h, c = [int(r[k]) for k in COLUMNS[5:]]
                    for value, lo, hi in (
                        (a, 10, 25),
                        (b, 10, 40),
                        (f, 1, 40),
                        (h, 10, 40),
                        (c, 1, 25),
                    ):
                        require(value == -1 or lo <= value <= hi, "Out of bounds")
                    require(np.isfinite(travel) and travel >= 0, "Travel")
                    require(h < 0 or (f > 0 and h >= f + 9), "Impossible hold")
                    if kind in {"grace", "brake"}:
                        require(c < 0 or c > 16, "Prefix drift")
                    if (kind, tag) in {
                        ("opening", "none"),
                        ("knots", "none"),
                        ("swivel", "zero"),
                        ("lookahead", "zero"),
                        ("diversity", "zero"),
                        ("echo", "zero"),
                        ("goalset", "none"),
                        ("secant", "none"),
                        ("rail", "none"),
                        ("select", "parity"),
                        ("fractional", "baseline"),
                    }:
                        require(c < 0, "Baseline prefix changed")
                    if c < 0:
                        require((h if h <= 25 else -1) == a, "Same commands, different result")
                    rows[tag].append((travel, a, b, f, h, c))
                    prior.append((travel, a, b))
                if pattern is None:
                    pattern = prior
                require(prior == pattern, "Unpaired reference")
        panels[str(draw)] = {t: stats(np.array(v)) for t, v in rows.items()}
        for t, v in rows.items():
            all_values.setdefault(t, []).extend(v)
    require(next(it, None) is None, "Extra records")
    totals = {t: stats(np.array(v)) for t, v in all_values.items()}
    return dict(
        by_draw=panels, combined=totals, attempts=sum(q["attempts"] for q in totals.values())
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=list(TAGS))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    src = OUT / args.kind
    table = render(args.kind, args.root) if args.root else (src / "cases.csv").read_text()
    data = summarize(args.kind, table)
    for name, body in (
        ("cases.csv", table),
        ("summary.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
    ):
        if args.out:
            require(args.root, "Regenerate tables from source records")
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / name).open("x") as out:
                out.write(body)
        else:
            require((src / name).read_text() == body, name)
    print(args.kind, data["attempts"])
    for tag, row in data["combined"].items():
        print(tag, row["attempts"], row["at25_vs_tempo"], row["curve_vs_recovery"]["30"])


if __name__ == "__main__":
    main()
