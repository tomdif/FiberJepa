"""Recompute the frozen handover analysis, keeping inputs and outcomes separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.transfer.records import read, require, sha

from .handover import FOLDER, LOCK, PRIMARY, TABLE, verify
from .handover_report import collect, summarize


def export(out, text, stats):
    """Only create a new directory. Never replace an input or existing result."""
    out.mkdir(parents=True, exist_ok=False)
    with (out / "outcomes.csv").open("x") as f:
        f.write(text)
    with (out / "summary.json").open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
        f.write("\n")


def audit(root=None, out=None):
    require(out is None or root is not None, "Need trajectory files for export")
    require(out is None or not out.exists(), "Choose a new directory")
    verify()
    records = (FOLDER / "outcomes.csv").read_text() if root is None else collect(root)
    result = summarize(records)
    if out is not None:
        export(out, records, result)
    expected = out if out is not None else FOLDER
    require(
        records == (expected / "outcomes.csv").read_text()
        and read(expected / "summary.json") == result,
        "Changed handover results",
    )
    require(sha(TABLE) == read(LOCK)["design"]["files"][str(TABLE)], "Changed input file")
    a, b, t = PRIMARY
    row = result["contrasts"][a + "_minus_" + b][str(t)]
    print("Handover", result["n"], row["gain_pp"], row["interval95_pp"], row["wins"], row["losses"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    audit(**vars(cli.parse_args()))
