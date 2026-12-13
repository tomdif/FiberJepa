"""Run upstream PAARBench's leaderboard metrics directly on released numeric traces.

The benchmark reports more than success. This optional audit uses its own
pinned schema and metrics implementation and the batched Frozen reference.
Only the test cohorts are included. The independent success comparisons in
this repository also account for some starts sharing a source episode.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .analyze_adapters import METHODS, STORE, panels, read, text
from .maze_audit import CONTROL, METHOD, PANELS, SHIFTS, TEST
from .references import COHORTS, HERE, ROOT, verify
from .registry import check, sha
from .slope_report import METHODS as OBJECTIVES
from .slope_report import SETTINGS as CONFIGS

PIN = {"numpy": "1.26.4", "pandas": "2.3.3", "scipy": "1.13.1"}
CATEGORIES = {**METHODS, **OBJECTIVES, "transport": METHOD, "off": CONTROL}
TARGET = HERE / "frontier"


def settings(kind):
    if kind in CONFIGS:
        return CONFIGS[kind]
    if kind == "transport":
        return PANELS
    if kind == "off":
        return SHIFTS
    return panels(kind)


def modules(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    verify(git("rev-parse", "HEAD") == check()["benchmark"], "Different upstream revision")
    verify(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "paarbench",
            "eval_outputs/frozen",
            "eval_outputs/adajepa_v2",
            "results/frozen",
            "results/adajepa_v2",
        ),
        "Modified scorer or references",
    )
    verify(
        all(importlib.metadata.version(k) == v for k, v in PIN.items()),
        "Use the specified metric dependencies",
    )
    sys.path.insert(0, str(root.resolve()))
    from paarbench import metrics, schema

    for m in (metrics, schema):
        verify(
            Path(m.__file__).resolve().parent == (root / "paarbench").resolve(),
            "Wrong installation",
        )
    return metrics, schema


def arrange(kind, root, traces, directory):
    """Restore the upstream folder layout without copying any evaluation data."""
    method = CATEGORIES[kind]
    name = "maze" if kind in ("transport", "off") else kind
    if kind in OBJECTIVES:
        name = "slope"
    manifest = read(HERE.parent / "artifacts" / f"paar-{name}.json")["files"]
    for panel in settings(kind):
        for tag in ("frozen", "adajepa_v2"):
            for cohort in TEST:
                folder = directory / tag / panel / cohort
                folder.parent.mkdir(parents=True, exist_ok=True)
                folder.symlink_to(
                    (root / "eval_outputs" / tag / panel / cohort).resolve(),
                    target_is_directory=True,
                )
        for seed in COHORTS:
            relative = Path(method) / panel / f"test{seed}"
            for p in sorted((traces / relative).glob("*.jsonl")):
                name = str(STORE / relative / p.name)
                verify(sha(p) == manifest[name]["sha256"], name)
                output = directory / relative / p.stem
                output.mkdir(parents=True)
                os.symlink(p.resolve(), output / "episodes.jsonl")


def expected(kind, panel):
    if kind in ("transport", "off"):
        return read(HERE / "maze/results.json")["settings"][panel][CATEGORIES[kind]]
    return read(HERE / f"{kind}-results.json")["test"][panel]["all"]


def rounded(row):
    if isinstance(row, dict):
        return {str(k): rounded(v) for k, v in row.items()}
    if isinstance(row, (list, tuple)):
        return [rounded(v) for v in row]
    if isinstance(row, float):
        return round(row, 8)
    return row


def generate(kind, root, traces):
    metrics, schema = modules(root)
    method = CATEGORIES[kind]
    output = {}
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        arrange(kind, root, traces, directory)
        for panel in settings(kind):
            frame = schema.load(directory, setting=panel)
            verify(set(frame["cohort"]) == set(TEST), "Unexpected cohort")
            output[panel] = {}
            for tag in ("frozen", "adajepa_v2", method):
                v = metrics.summarize(frame, tag, panel, frozen_method="frozen")
                if tag != method:
                    baseline = read(root / "results" / tag / f"{panel}.json")
                    verify(
                        baseline["n"] == v["n"]
                        and abs(v["success"] - baseline["success"]) < 1.0e-9,
                        "Incorrect reference",
                    )
                output[panel][tag] = rounded(v)
    return dict(revision=check()["benchmark"], dependencies=PIN, metrics=output)


def validate(kind, record):
    verify(record["revision"] == check()["benchmark"] and record["dependencies"] == PIN, "Protocol")
    verify(tuple(record["metrics"]) == tuple(settings(kind)), "Missing setting")
    method = CATEGORIES[kind]
    for panel, index in record["metrics"].items():
        ref = expected(kind, panel)
        verify(set(index) == {"frozen", "adajepa_v2", method}, "Expected all three methods")
        for tag, v in index.items():
            verify(
                v["method"] == tag and v["setting"] == panel and v["reference"] == "frozen",
                "Configuration",
            )
            verify(v["n"] == ref["n"] and 0 <= v["success"] <= 1, "Cohort size")
            if tag == method:
                verify(abs(ref["hits"] / ref["n"] - v["success"]) < 1.0e-8, "Success mismatch")
            if tag == "frozen":
                continue
            verify(v["n_paired"] == v["n"] == v["compounding"]["n_episodes"], "Unpaired")
            verify(len(v["compounding"]["by_replan"]) == 20, "Replan count")
            tail = v["catastrophe"]
            verify(tail["n"] == v["regret"]["n"] == v["distance"]["n"], "Tail size")
            if tail["n"] > 0:
                verify(
                    tail["multiple"] == 2
                    and abs(tail["n_catastrophes"] / tail["n"] - tail["catastrophe_rate"]) < 1.0e-8,
                    "Tail rate",
                )
        v = index[method]
        dist = v["distance"]
        print(
            method,
            panel,
            ref["hits"],
            ref["n"],
            "misses",
            dist["n"],
            "delta",
            dist["median_paired_delta"],
            "catastrophe",
            v["catastrophe"]["catastrophe_rate"],
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kinds", nargs="+", choices=list(CATEGORIES))
    cli.add_argument("--root", type=Path, help=f"Pinned PAARBench checkout, for example {ROOT}")
    cli.add_argument("--traces", type=Path, default=STORE)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    verify(args.root or not args.write, "Reproduce from traces to write")
    for kind in args.kinds:
        out = TARGET / f"{kind}.json"
        if args.root:
            record = generate(kind, args.root, args.traces)
        else:
            record = json.loads(out.read_text())
        validate(kind, record)
        if args.write:
            TARGET.mkdir(exist_ok=True)
            with out.open("x") as f:
                f.write(text(record))
        else:
            verify(out.read_text() == text(record), out)


if __name__ == "__main__":
    main()
