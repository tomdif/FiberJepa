"""Check action replay and subsequent closed-loop behavior under public reset variation."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .exploration import trial
from .interval_lock import lock
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_lock import lock as prior
from .transfer_report import describe, pair
from .turn_methods import PUBLIC
from .turn_public_report import LEDGER as PREVIOUS
from .turn_repeat import OUT, params
from .turn_reset import ALTERNATIVES, REPORT
from .turn_return import FOLDER

LEDGER = FOLDER / "repeat.csv"
SUMMARY = FOLDER / "repeat.json"
HEADER = ("method", "reset", "fit", "case", "episode", "start", "first")
LIMIT = 90


def cases():
    rows = [r for r in csv.DictReader(PREVIOUS.read_text().splitlines()) if r["task"] == "pusht"]
    check(len(rows) == 50 and [int(r["case"]) for r in rows] == list(range(50)), "Order")
    return rows


def identity(k, j, s, r):
    return (k, str(j), str(s), r["case"], r["source_episode"], r["start"])


def extract(raw):
    data, key = lock()
    base, _ = prior()
    files = inventory("unified-resets")
    visited = set()
    panel = cases()
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(HEADER)
    for k in PUBLIC:
        for j in range(len(ALTERNATIVES)):
            for s in FITS:
                path = raw / str(j) / str(s) / (k + ".json")
                proof = path.with_suffix(".verified.json")
                for f in (path, proof):
                    name = str(OUT / f.relative_to(raw))
                    check(
                        name not in visited and sha(f.read_bytes()) == files[name]["sha256"], "File"
                    )
                    visited.add(name)
                obj = read(path)
                check(obj["config"] == params(data, key, base, j, s, k), "Configuration")
                check(read(proof) == receipt(path, key, obj["records"]), "Receipt")
                for c, r in zip(panel, obj["records"], strict=True):
                    check(
                        r["row"] == 76 * int(c["case"])
                        and r["episode"] == int(c["source_episode"])
                        and r["start"] == int(c["start"]),
                        "Pair",
                    )
                    w.writerow((*identity(k, j, s, c), trial(r, 2, LIMIT)))
    check(visited == set(files) and len(visited) == 288, "Incomplete")
    return text.getvalue()


def report(text):
    source = csv.reader(io.StringIO(text))
    check(tuple(next(source)) == HEADER, "Header")
    audit = read(REPORT)
    manifest = inventory("unified-clock")
    check(all(manifest[f]["sha256"] == sig for f, sig in audit["files"].items()), "Recorded paths")
    check(audit["seeds"] == list(ALTERNATIVES) and len(audit["poses"]) == 50, "Reset cases")
    panel = cases()
    tables = {}
    result = {}
    for k in PUBLIC:
        original = np.array([[int(c[f"{k}_{s}"]) for s in FITS] for c in panel])
        raw = audit["results"][k]["traces"]
        check(len(raw) == 150, "Fixed trials")
        fixed = np.empty((len(ALTERNATIVES), 50, 3), int)
        for p, s in enumerate(FITS):
            for i in range(50):
                a, b, *r = raw[p * 50 + i]
                check(
                    a == s and b == i and original[i, p] == r[0] and len(r) == len(ALTERNATIVES),
                    "Fixed policy",
                )
                fixed[:, i, p] = r
        closed = np.zeros_like(fixed)
        for j in range(len(ALTERNATIVES)):
            for p, s in enumerate(FITS):
                for i, c in enumerate(panel):
                    *prefix, t = next(source)
                    check(tuple(prefix) == identity(k, j, s, c), "Labels")
                    closed[j, i, p] = int(t)
        check(all(0 <= x.min() <= x.max() <= 90 for x in (fixed, closed)), "Limits")
        tables[k] = closed
        result[k] = dict(
            recorded=describe(original, LIMIT),
            fixed=[describe(v, LIMIT) for v in fixed],
            closed=[describe(v, LIMIT) for v in closed],
            versus_first_run=[pair(v, original, LIMIT) for v in closed],
            versus_repeated=[pair(v, closed[0], LIMIT) for v in closed],
            versus_fixed=[pair(v, z, LIMIT) for v, z in zip(closed, fixed, strict=True)],
            always_solved=int((closed > 0).all(0).sum()),
            ever_solved=int((closed > 0).any(0).sum()),
            same_seed_changed=int((original != closed[0]).sum()),
        )
    check(next(source, None) is None, "Extra records")
    pairs = {}
    for k, c in [
        ("late", "rolling"),
        ("wide", "unified"),
        ("both", "late"),
        ("late_final", "rolling_final"),
        ("both_final", "late_final"),
    ]:
        pairs[k + "-" + c] = [pair(a, b, 90) for a, b in zip(tables[k], tables[c], strict=True)]
    states = []
    for j, base in enumerate(ALTERNATIVES):
        group = [p["alternatives"][j] for p in audit["poses"]]
        check(all(item["prior"] == base for item in group), "Seeds")
        states.append(
            dict(
                seed=base,
                different_rgb=sum(v["image_changed"] for v in group),
                different_state=sum(v["pose_difference"] > 1e-8 for v in group),
                median_mean_abs_rgb=float(np.median([v["mean_abs_rgb"] for v in group])),
            )
        )
    return dict(
        ledger=sha(text.encode()), resets=states, trial_count=7200, methods=result, paired=pairs
    )


def main(raw, write):
    check(raw or not write, "Need release")
    text = extract(raw) if raw else LEDGER.read_text()
    result = report(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, result, write)
    for k, d in result["methods"].items():
        print(
            k,
            [x["solved"] for x in d["closed"]],
            d["always_solved"],
            d["ever_solved"],
            d["same_seed_changed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
