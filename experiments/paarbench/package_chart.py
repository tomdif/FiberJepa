"""Package the selected chart weights and install a self-contained upstream method."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .charts import Chart
from .features import SETTINGS
from .fit_chart import SEED

MODULE = Path(__file__).resolve().parent
PARAMS = ("adapter.py", "method.yaml", "README.md")
MODEL = Path("models/paar-charts")


def pack(folder, weights):
    weights.mkdir(parents=True, exist_ok=True)
    for name in SETTINGS:
        report = json.loads((folder / f"{name}.json").read_text())
        signature = report["encoder"]
        source = folder / f"{name}-0.4-20.pt"
        record = torch.load(source, weights_only=True, map_location="cpu")
        chart = Chart()
        chart.load_state_dict(record, strict=True)
        if not all(p.isfinite().all() for p in record.values()):
            raise ValueError("Invalid weights")
        filename = weights / f"chart_{signature[:16]}.pt"
        with filename.open("xb") as f:
            torch.save(dict(model=record, encoder=signature, seed=SEED, task=name, steps=20), f)
        print(filename, sum(p.numel() for p in chart.parameters()), flush=True)


def install(repo, weights):
    directory = repo / "methods/fiber_chart"
    paths = {k: MODULE / "fiber_chart" / k for k in PARAMS}
    paths["fiber_chart_core.py"] = MODULE / "charts.py"
    paths["fiber_bridge_core.py"] = MODULE / "fiber_bridge/adapter.py"
    names = set()
    for src in sorted(weights.glob("chart_*.pt")):
        record = torch.load(src, map_location="cpu", weights_only=True)
        if src.name != f"chart_{record['encoder'][:16]}.pt":
            raise ValueError("Encoder digest does not match filename")
        Chart().load_state_dict(record["model"], strict=True)
        paths[src.name] = src
        names.add(record["task"])
    if names != set(SETTINGS) or not (repo / "paarbench/adapter.py").is_file():
        raise ValueError("Expect a PAARBench checkout and both encoders' chart weights")
    directory.mkdir(exist_ok=False)
    for k, src in paths.items():
        shutil.copyfile(src, directory / k)
    print("Installed", len(paths), "files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("pack", "install"))
    cli.add_argument("--repo", type=Path, default=Path("research/PAARBench"))
    cli.add_argument("--folder", type=Path, default=Path("scratch/short"))
    cli.add_argument("--weights", type=Path, default=MODEL)
    args = cli.parse_args()
    if args.operation == "pack":
        pack(args.folder, args.weights)
    else:
        install(args.repo, args.weights)
