"""Audit four-task comparisons on previously used public evaluation draws."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .published import COLUMNS, draws
from .transcript import (
    DOCS,
    EVAL,
    FITS,
    TASKS,
    check,
    counts,
    emit,
    inventory,
    packet,
    read,
    sha,
)

COLD = "unseen_history"
PANELS = {"official": EVAL, COLD: EVAL, "cold": (42,)}
RULES = {"shared": "primary", "paths": "paths", "e5": "feedback", "open": "open"}


def keys():
    for panel in PANELS:
        for row in draws("official" if panel == COLD else panel):
            yield (panel, *(row[k] for k in COLUMNS[1:]))


def location(rule, seed, panel, task, e):
    if rule == "e5" and panel != COLD:
        return Path("feedback") / task / f"s{seed}_{panel}_{e}.json"
    if rule == "shared":
        stem = f"tracker_shared_full_{seed}_local"
    elif rule == "e5":
        stem = f"e5_{seed}"
    else:
        stem = f"shared_full_{seed}"
    return Path("public") / stem / RULES[rule] / task / f"{panel}_{e}.json"


def plan(fits):
    return {**{k: fits for k in ("shared", "paths")}, "e5": FITS, "open": (0,)}


def extract(raw, fits, manifest):
    table = {k: {} for k in keys()}
    methods = {}
    over = {}
    peer = read(DOCS / "peer.json")["policies"]
    with (DOCS / "feedback.csv").open() as f:
        old = {tuple(r[k] for k in COLUMNS): r for r in csv.DictReader(f)}
    for rule, group in plan(fits).items():
        for seed in group:
            name = f"{rule}_{seed}"
            for panel, runs in PANELS.items():
                if panel == COLD and rule == "open":
                    continue
                for task in TASKS:
                    for e in runs:
                        rel = location(rule, seed, panel, task, e)
                        meta, rows = packet(rel, manifest, raw, bound=rule != "e5")
                        p = meta["policy"]
                        check(
                            meta["task"] == task
                            and meta["panel"] == panel
                            and meta["history"] == (panel == "official")
                            and meta["seed"] == e
                            and meta["batch"] == 10
                            and len(rows) == (50 if panel == "cold" else 100),
                            "Evaluation schedule",
                        )
                        check(
                            p["seed"] == seed and p["commit"] == (25 if rule == "open" else 5),
                            "Feedback",
                        )
                        if rule == "e5":
                            expected = {
                                **peer[task][str(seed)],
                                "commit": 5,
                                "horizons": [5, 4, 3, 2, 1] * 2,
                            }
                            # The original peer runner also logged its stand-alone test image.
                            if panel == COLD:
                                expected.pop("probe")
                            check(p == expected, "E5 reference")
                            high = over.setdefault(panel, {}).setdefault(
                                task, dict(above=0, max_abs=0.0)
                            )
                            for r in read(raw / rel)["records"]:
                                peak = float(np.abs(r["actions"]).max())
                                high["above"] += int(peak > 1.000001)
                                high["max_abs"] = max(high["max_abs"], peak)
                        else:
                            stem = rel.parts[1]
                            check(
                                p["ckpt"] == manifest[f"models/shared/{stem}.pt"]["sha256"],
                                "Weights",
                            )
                            check(methods.setdefault(name, p) == p, "Changed decision rule")
                            if rule == "shared":
                                check(
                                    p["parameters"] == 3008653
                                    and p["forecasts"] == 225
                                    and p["updates"] == 58000,
                                    "Architecture",
                                )
                                for src, digest in p["source"].items():
                                    check(
                                        manifest[f"models/shared/{src}"]["sha256"] == digest,
                                        "Source",
                                    )
                        for row, episode, start, first in rows:
                            key = (panel, task, str(e), str(row), str(episode), str(start))
                            check(name not in table[key], "Duplicate")
                            if rule == "e5" and panel != COLD:
                                check(first == int(old[key][f"fit_{seed}"]), "Previous rerun")
                            table[key][name] = first
    s = io.StringIO()
    names = [f"{r}_{i}" for r, group in plan(fits).items() for i in group]
    w = csv.DictWriter(s, fieldnames=(*COLUMNS, *names), lineterminator="\n")
    w.writeheader()
    for key, row in table.items():
        w.writerow({**dict(zip(COLUMNS, key, strict=True)), **row})
    return s.getvalue(), dict(methods=methods, e5_action_limits=over)


def compare(a, b):
    check(a.shape == b.shape, "Paired trials")
    return dict(
        gains=int(((a > 0) & (b == 0)).sum()),
        losses=int(((a == 0) & (b > 0)).sum()),
        net=int((a > 0).sum() - (b > 0).sum()),
    )


def recount(text, fits):
    rows = list(csv.DictReader(io.StringIO(text)))
    check([tuple(r[k] for k in COLUMNS) for r in rows] == list(keys()), "Expected public starts")
    data = {}
    for panel in PANELS:
        out = {}
        for task in (*TASKS, "all"):
            subset = [
                r for r in rows if r["panel"] == panel and (r["task"] == task or task == "all")
            ]
            values = {}
            totals = {}
            for rule, seeds in plan(fits).items():
                if rule == "open" and panel == COLD:
                    check(all(r["open_0"] == "" for r in subset), "Unknown record")
                    continue
                for seed in seeds:
                    name = f"{rule}_{seed}"
                    values[name] = np.array([int(r[name]) for r in subset])
                    totals[name] = counts(values[name])
            groups = {}
            for name in ("shared", "paths", "e5"):
                groups[name] = np.concatenate([values[f"{name}_{i}"] for i in fits])
            out[task] = dict(
                outcomes=totals,
                matched={k: counts(v) for k, v in groups.items()},
                paired={k: compare(groups["shared"], groups[k]) for k in ("e5", "paths")},
            )
        data[panel] = out
    return data


def run(raw=None, write=False, repeats=False):
    fits = FITS if repeats else (0,)
    name = "familiar" if repeats else "familiar-first"
    path = DOCS / (name + ".csv")
    detail = DOCS / (name + ".json")
    if raw:
        bundles = [
            "shared-base",
            "shared-policy",
            "shared-discovery",
            "shared-public",
            "shared-feedback",
        ]
        if repeats:
            bundles.append("shared-replication")
        manifest = {p: v for b in bundles for p, v in inventory(b).items()}
        text, evidence = extract(raw, fits, manifest)
        emit(path, text, write)
    else:
        check(not write, "Require action data to write")
        text = path.read_text()
        evidence = read(detail)["evidence"]
    if repeats:
        first = list(csv.DictReader((DOCS / "familiar-first.csv").open()))
        for a, b in zip(first, csv.DictReader(io.StringIO(text)), strict=True):
            check(all(b[k] == v for k, v in a.items()), "Changed earlier result")
    methods = evidence["methods"]
    for key in ("shared", "paths"):
        check(
            all(methods[f"{key}_{s}"]["rule"] == methods[f"{key}_0"]["rule"] for s in fits),
            "One rule",
        )
    data = recount(text, fits)
    record = dict(fits=list(fits), csv_sha256=sha(text.encode()), evidence=evidence, panels=data)
    emit(detail, record, write)
    for panel, result in data.items():
        print(
            panel,
            [
                (k, v["by"]["25"], v["solved"], round(v["capped"], 2))
                for k, v in result["all"]["matched"].items()
            ],
            result["all"]["paired"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--repeats", action="store_true")
    run(**vars(cli.parse_args()))
