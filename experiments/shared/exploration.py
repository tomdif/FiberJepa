"""Summarize and audit exploratory trials on the calibration and route panels."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .transcript import DOCS, ROOT, check, emit, inventory, read, sha

DEST = DOCS / "routes"
FIELDS = (
    "regime",
    "panel",
    "task",
    "seed",
    "method",
    "budget",
    "index",
    "row",
    "episode",
    "start",
    "family",
    "first",
)
SOURCES = {"routes": "shared-routes", "proposals": "shared-proposals", "retry": "shared-retry"}
CLOCKS = {"distance": (75, 90, 585681513, 128), "breadth": (75, 210, 42, 64)}
STEPS = (25, 50, 75, 90, 105, 150, 210)


def trial(item, width, budget):
    h = item["first_hit"]
    u = np.asarray(item["actions"], dtype="<f4")
    check(0 <= h <= budget and bool(h) == item["success"], "Inconsistent success")
    check(u.shape == (h or budget, width) and np.abs(u).max() <= 1.000001, "Invalid command")
    check(
        sha(np.pad(u, ((0, budget - len(u)), (0, 0))).tobytes()) == item["actions_sha256"],
        "Action digest",
    )
    return h


def load_runs(name, root):
    sets = inventory(SOURCES[name])
    fits = {}
    for source in (
        "shared-base",
        "shared-policy",
        "shared-replication",
        "shared-routes",
        "shared-proposals",
        SOURCES[name],
    ):
        fits.update(
            {d["sha256"]: str(k) for k, d in inventory(source).items() if k.endswith(".pt")}
        )
    table = io.StringIO()
    w = csv.writer(table, lineterminator="\n")
    w.writerow(FIELDS)
    methods = {}
    for path, data in sets.items():
        if path.endswith(".pt"):
            continue
        local = Path(path).relative_to(ROOT)
        text = (root / local).read_bytes()
        check(data["sha256"] == sha(text) and data["bytes"] == len(text), "Invalid trace " + path)
        obj = json.loads(text)
        c = obj["config"]
        who = c["policy"]
        task = c["task"]
        variant = c["variant"]
        seed = who["seed"]
        roster = local.parts[0]
        if roster in ("distance", "breadth"):
            panel = roster
            check(
                local == Path(roster) / "development" / str(seed) / (variant + ".json"),
                "Development file",
            )
        elif roster == "balance":
            panel = c["panel"]
            check(local == Path(roster) / str(seed) / variant / (panel + ".json"), "Balance file")
        else:
            check(roster in ("portable", "renew"), "Unrecognized source")
            panel = c["panel"]
            check(local == Path(roster) / panel / str(seed) / (variant + ".json"), "Mobile file")
        offset, budget, draw, count = CLOCKS.get(
            panel, (25, 50, 867254, 256 if panel in ("extension", "geometry", "angles") else 64)
        )
        check(who["ckpt"] in fits and who["commit"] == 5 and who["device"] == "cuda", "Actor")
        check(
            c["offset"] == offset
            and c["budget"] == budget
            and c["seed"] == draw
            and c["history"] is False
            and not c.get("smoke")
            and c["batch"] == (10 if panel == "breadth" else 16),
            "Timing or history",
        )
        check(len(obj["records"]) == count and c.get("n", count) == count, "Size")
        key = "/".join((roster, str(seed), variant))
        check(methods.setdefault(key, who) == who, "Changing settings")
        for j, r in enumerate(obj["records"]):
            f = obj["family"][j] if panel == "distance" else -1
            h = trial(r, 5 if task == "cube" else 2, budget)
            w.writerow(
                [
                    roster,
                    panel,
                    task,
                    seed,
                    variant,
                    budget,
                    j,
                    r["row"],
                    r["episode"],
                    r["start"],
                    f,
                    h,
                ]
            )
    return table.getvalue(), methods


def group_result(x, limit):
    check(x.ndim == 1 and (x >= 0).all() and (x <= limit).all(), "Deadline")
    return dict(
        solved=int((x > 0).sum()),
        by={str(n): int(((x > 0) & (x <= n)).sum()) for n in STEPS if n <= limit},
        mean=round(float(np.where(x, x, limit).mean()), 6),
    )


def gains(x, y, family):
    success = x > 0
    before = y > 0
    delta = success.astype(int) - before.astype(int)
    row = dict(recovered=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    if min(family) >= 0:
        grouped = np.array([delta[family == k].sum() for k in sorted(set(family))])
        check(len(grouped) == 16, "Reset families")
        row.update(better=int((grouped > 0).sum()), worse=int((grouped < 0).sum()))
    return row


def calculate(text, methods, name):
    inp = csv.DictReader(io.StringIO(text))
    check(tuple(inp.fieldnames) == FIELDS, "Header")
    results = defaultdict(dict)
    ids = {}
    trials = 0
    for r in inp:
        key = "/".join((r["regime"], r["panel"], r["seed"]))
        method = r["method"]
        series = results[key].setdefault(method, [])
        idx = int(r["index"])
        check(len(series) == idx, "Misordered traces")
        signature = tuple(r[k] for k in ("task", "budget", "row", "episode", "start", "family"))
        check(ids.setdefault((key, idx), signature) == signature, "Unmatched cases")
        series.append(int(r["first"]))
        trials += 1
    report = {}
    for key, block in results.items():
        regime, panel, seed = key.split("/")
        records = [ids[key, j] for j in range(len(next(iter(block.values()))))]
        check(len(set(r[2:] for r in records)) == len(records), "Repeated case")
        family = np.array([int(r[-1]) for r in records])
        budget = int(records[0][1])
        series = {k: np.array(v) for k, v in block.items()}
        check(all(len(v) == len(records) for v in series.values()), "Unequal coverage")
        table = {}
        for k, v in series.items():
            actor = methods["/".join((regime, seed, k))]
            table[k] = dict(
                **group_result(v, budget),
                parameters=actor["parameters"],
                forecasts=actor.get("forecasts", 41),
            )
            table[k]["vs"] = {
                n: gains(v, w, family)
                for n, w in series.items()
                if n != k
                and n
                in (
                    "same",
                    "shared",
                    "unmapped",
                    "straight",
                    "no_prior_225",
                    "no_prior_641",
                    "no_prior_wide",
                    "medium",
                    "continuous",
                )
            }
        report[key] = dict(n=len(records), budget=budget, table=table)
        print(key, len(records), {k: m["solved"] for k, m in table.items()})
    if name == "retry":
        check(trials == 1920 and len(results) == 3 and len(methods) == 15, "Retry grid")
    if name == "routes":
        check(trials == 5376 and len(results) == 9 and len(methods) == 30, "Original exploration")
    return dict(ledger=sha(text.encode()), trials=trials, panels=report, methods=methods)


def main(name, raw, write):
    path = DEST / (name + ".csv")
    summary = path.with_suffix(".json")
    if raw:
        text, policies = load_runs(name, raw)
        if write:
            DEST.mkdir(parents=True, exist_ok=True)
        data = calculate(text, policies, name)
        emit(path, text, write)
    else:
        check(not write, "Raw traces required")
        text = path.read_text()
        data = calculate(text, read(summary)["methods"], name)
    emit(summary, data, write)
    print("Verified", data["trials"], "development attempts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=SOURCES)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
