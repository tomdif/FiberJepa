"""Build a self-contained method directory for the upstream PAARBench runner."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from .charts import Chart
from .delta import Delta
from .features import SETTINGS, checksum
from .fit_delta import SEED
from .package_chart import MODEL, MODULE, PARAMS

WEIGHTS = Path("models/paar-delta")


def validate(charts=MODEL, weights=WEIGHTS):
    names, files = set(), {}
    for file in sorted(weights.glob("delta_*.pt")):
        state = torch.load(file, map_location="cpu", weights_only=True)
        code = state["encoder"][:16]
        chart = charts / f"chart_{code}.pt"
        first = torch.load(chart, map_location="cpu", weights_only=True)
        if file.name != f"delta_{code}.pt" or checksum(chart) != state["chart"]:
            raise ValueError("Mismatched checkpoint")
        if state["seed"] != SEED or state["encoder"] != first["encoder"]:
            raise ValueError("Unexpected weights")
        if state["task"] in names or state["task"] != first["task"]:
            raise ValueError("Conflicting base task")
        for cls, record in ((Chart, first), (Delta, state)):
            cls().load_state_dict(record["model"], strict=True)
            if any(not p.isfinite().all() for p in record["model"].values()):
                raise ValueError("Bad weights")
        names.add(state["task"])
        files.update({p.name: p for p in (file, chart)})
    if names != set(SETTINGS):
        raise ValueError("Need all four auxiliary networks")
    return files


def install(repo, charts=MODEL, weights=WEIGHTS):
    paths = validate(charts, weights)
    paths.update({k: MODULE / "fiber_delta" / k for k in PARAMS})
    paths["fiber_bridge_core.py"] = MODULE / "fiber_bridge/adapter.py"
    paths["fiber_chart_core.py"] = MODULE / "charts.py"
    paths["fiber_delta_core.py"] = MODULE / "delta.py"
    if not (repo / "paarbench/adapter.py").is_file():
        raise ValueError("Expected upstream checkout")
    dest = repo / "methods/fiber_delta"
    dest.mkdir(exist_ok=False)
    for name, path in paths.items():
        shutil.copyfile(path, dest / name)
    print("Installed", len(paths), "files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path)
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    cli.add_argument("--charts", type=Path, default=MODEL)
    args = cli.parse_args()
    if args.repo:
        install(args.repo, args.charts, args.weights)
    else:
        print("Verified", len(validate(args.charts, args.weights)), "auxiliary networks")
