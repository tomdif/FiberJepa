"""Separate single-decision error checks from the effects of accumulating error."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from experiments.shared.exploration import trial
from experiments.shared.horizon_report import TASKS as LONG
from experiments.shared.transcript import FITS, ROOT, TASKS, check, emit, inventory, read, sha
from experiments.shared.transfer import receipt
from experiments.shared.transfer_lock import lock
from experiments.shared.unified_public import OUT as ORIGINAL
from fiber.bounded import TOLERANCE

BASE = Path("benchmarks/performance/bounded")
HEAD = (
    "panel",
    "task",
    "seed",
    "index",
    "episode",
    "start",
    "budget",
    "ordinary",
    "bounded",
    "identical",
    "same_prefix",
    "requests",
    "eligible",
    "skipped",
)
LEDGER = BASE / "paired.csv"
SUMMARY = BASE / "summary.json"


def timer(host, task):
    raw = read(BASE / host / (task + ".json"))
    earlier = read(BASE.parent / "shared" / host / (task + "_unified.json"))
    check(
        all(
            raw[k] == earlier[k] for k in ("task", "batch", "warmup", "device", "inputs", "starts")
        ),
        "Inputs",
    )
    check(raw["tolerance"] == TOLERANCE and raw["model"] == earlier["policy"]["ckpt"], "Policy")
    runs = raw["runs"]
    check(len(runs) == 50 and all(len(r) == 5 for r in runs), "Streams")
    values = [v for r in runs for v in r]
    for v in values:
        check(v["skip"] in (0, 1) and v["full_ns"] > 0 and v["approx_ns"] > 0, "Call")
        check(0 <= max(v["error"], v["carry"]) <= TOLERANCE + 0.000002, "Error bound")
        if not v["skip"]:
            check(v["full"] == v["bounded"] and v["carry"] == 0, "Unskipped result")

    def quantiles(rows, key):
        times = np.array([v[key] for v in rows]) / 1e6
        return np.quantile(times, [0.5, 0.95]).round(5).tolist()

    return dict(
        calls=len(values),
        skipped=sum(r["skip"] for r in values),
        exact=sum(r["full"] == r["bounded"] for r in values),
        maximum=max(v["error"] for v in values),
        maximum_carry=max(v["carry"] for v in values),
        timings={
            k: dict(
                first=quantiles([r[0] for r in runs], k),
                feedback=quantiles([v for r in runs for v in r[1:]], k),
            )
            for k in ("full_ns", "approx_ns")
        },
    )


def extract(raw):
    registry, sig = lock()
    manifests = {**inventory("unified-bounded"), **inventory("unified-public")}
    result = io.StringIO()
    w = csv.writer(result, lineterminator="\n")
    w.writerow(HEAD)
    for panel, tasks in (("cold", TASKS), ("horizon", LONG)):
        long = panel == "horizon"
        for t in tasks:
            for seed in FITS:
                path = Path("bounded") / panel / t / (str(seed) + ".json")
                control = ORIGINAL.relative_to(ROOT) / (
                    Path("horizon") / t / f"unified_{seed}.json"
                    if long
                    else Path("familiar") / t / str(seed) / "cold_42.json"
                )
                expected = registry["policies"][str(seed)]["unified"]
                offset, budget = LONG[t] if long else (25, 50)
                files = []
                for name in (path, control):
                    p = raw / name
                    cert = p.with_suffix(".verified.json")
                    for f in (p, cert):
                        check(
                            sha(f.read_bytes())
                            == manifests[str(ROOT / f.relative_to(raw))]["sha256"],
                            "Action files",
                        )
                    d = read(p)
                    check(read(cert) == receipt(p, sig, d["records"]), "Physical replay")
                    cfg = d["config"]
                    check(
                        cfg["task"] == t
                        and cfg["seed"] == 42
                        and not cfg["history"]
                        and cfg["offset"] == offset
                        and cfg["budget"] == budget
                        and cfg["batch"] == 10,
                        "Setup",
                    )
                    check(
                        cfg["policy"]
                        == (
                            expected
                            if name == control
                            else {
                                **expected,
                                "tolerance": TOLERANCE,
                                "model": "Unified with bounded search omission",
                            }
                        ),
                        "Model",
                    )
                    files.append(d)
                a, b = files
                observed = 0
                check(len(a["records"]) == len(b["records"]) == 50, "Draw count")
                for i, (v, u) in enumerate(zip(a["records"], b["records"], strict=True)):
                    check(
                        all(v[k] == u[k] for k in ("row", "episode", "start")), "Unmatched images"
                    )
                    w0 = 5 if t == "cube" else 2
                    x, y = trial(u, w0, budget), trial(v, w0, budget)
                    observed += ((y or budget) + 4) // 5
                    common = 0
                    for l, r in zip(u["actions"], v["actions"]):
                        if l != r:
                            break
                        common += 1
                    w.writerow(
                        (
                            panel,
                            t,
                            seed,
                            i,
                            v["episode"],
                            v["start"],
                            budget,
                            x,
                            y,
                            int(v["actions_sha256"] == u["actions_sha256"]),
                            common,
                            *[a["calls"][k] for k in ("requests", "eligible", "skipped")],
                        )
                    )
                check(observed == a["calls"]["requests"], "Feedback requests")
    return result.getvalue()


def summarize(text):
    table = csv.DictReader(io.StringIO(text))
    check(tuple(table.fieldnames) == HEAD, "Header")
    rows = list(table)
    check(len(rows) == 1050, "Coverage")
    out = {}
    for panel, tasks in (("cold", TASKS), ("horizon", LONG)):
        for task in tasks:
            g = [r for r in rows if r["panel"] == panel and r["task"] == task]
            check(
                [(int(r["seed"]), int(r["index"])) for r in g]
                == [(s, i) for s in FITS for i in range(50)],
                "Series",
            )
            x = np.array([int(r["ordinary"]) for r in g])
            y = np.array([int(r["bounded"]) for r in g])
            budget = int(g[0]["budget"])
            check(x.min() >= 0 and y.min() >= 0 and max(x.max(), y.max()) <= budget, "Deadlines")
            calls = {
                k: sum(int(r[k]) for r in g[::50]) for k in ("requests", "eligible", "skipped")
            }
            check(calls["requests"] >= calls["eligible"] >= calls["skipped"] >= 0, "Search count")
            out[panel + "/" + task] = dict(
                ordinary=int((x > 0).sum()),
                bounded=int((y > 0).sum()),
                gains=int(((x == 0) & (y > 0)).sum()),
                losses=int(((x > 0) & (y == 0)).sum()),
                hits_changed=int((x != y).sum()),
                identical=sum(int(r["identical"]) for r in g),
                cost_change=int((np.where(y, y, budget) - np.where(x, x, budget)).sum()),
                **calls,
            )
    return dict(
        ledger=sha(text.encode()),
        traces=out,
        replay={device: {k: timer(device, k) for k in TASKS} for device in ("apple", "rtx")},
    )


def main(raw, write):
    check(raw or not write, "Raw evidence required")
    text = extract(raw) if raw else LEDGER.read_text()
    report = summarize(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, report, write)
    for k, v in report["traces"].items():
        print(k, v["ordinary"], v["bounded"], v["gains"], v["losses"], v["hits_changed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
