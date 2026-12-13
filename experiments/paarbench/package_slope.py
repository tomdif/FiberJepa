"""Check the lineage of both continuation objectives and build a PAARBench method."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from .delta import Delta
from .features import SETTINGS, checksum
from .fit_slope import CANDIDATES, SEED
from .package_chart import MODEL, MODULE, PARAMS
from .package_delta import WEIGHTS
from .package_delta import validate as base

SLOPE = Path("models/paar-slope")


def validate(charts=MODEL, delta=WEIGHTS, weights=SLOPE):
    files = base(charts, delta)
    tasks = set()
    for tag, weight in CANDIDATES.items():
        names = set()
        for f in sorted(weights.glob(f"{tag}_*.pt")):
            rec = torch.load(f, map_location="cpu", weights_only=True)
            code = rec["encoder"][:16]
            origin = files[f"delta_{code}.pt"]
            previous = torch.load(origin, map_location="cpu", weights_only=True)
            if rec["task"] != previous["task"] or rec["preview"] or rec["seed"] != SEED:
                raise ValueError("Source or sampling")
            if rec["tag"] != tag or rec["weight"] != weight or f.name != f"{tag}_{code}.pt":
                raise ValueError("Mislabeled objective")
            if (
                rec["initial"] != checksum(origin)
                or rec["chart"] != previous["chart"]
                or rec["encoder"] != previous["encoder"]
            ):
                raise ValueError("Source model")
            if (rec["train"], rec["validation"], rec["intervals"]) != (7273, 824, 109095):
                raise ValueError("Wrong practice")
            Delta().load_state_dict(rec["model"], strict=True)
            if not all(p.isfinite().all() for p in rec["model"].values()):
                raise ValueError("Invalid parameter")
            names.add(rec["task"])
            files[f.name] = f
        if names != set(SETTINGS):
            raise ValueError("Missing or unexpected base model")
        tasks.update(names)
    if len(files) != 8 or tasks != set(SETTINGS):
        raise ValueError("Incomplete method")
    return files


def install(repo):
    files = validate()
    files.update({k: MODULE / "fiber_slope" / k for k in PARAMS})
    files["fiber_bridge_core.py"] = MODULE / "fiber_bridge/adapter.py"
    files["fiber_chart_core.py"] = MODULE / "charts.py"
    files["fiber_delta_core.py"] = MODULE / "delta.py"
    files["fiber_delta_runtime.py"] = MODULE / "fiber_delta/adapter.py"
    if not (repo / "paarbench/adapter.py").is_file():
        raise ValueError("Expected PAARBench checkout")
    dest = repo / "methods/fiber_slope"
    dest.mkdir(exist_ok=False)
    for k, v in files.items():
        shutil.copyfile(v, dest / k)
    print("Installed", len(files), "files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path)
    opts = cli.parse_args()
    if opts.repo:
        install(opts.repo)
    else:
        print("Verified", len(validate()), "auxiliary networks")
