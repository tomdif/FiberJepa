"""Verify the numerical Orbit release and summarize all three training runs."""

from __future__ import annotations

import argparse
import json

import torch

from experiments.paarbench.references import verify
from experiments.paarbench.registry import HERE, sha
from fiber.orbit.model import HOME, Contact

from .data import DIGESTS

OUT = HERE / "orbit"
WEIGHTS = HERE.parent / "artifacts/orbit-models.json"
CONTROLS = HERE.parent / "artifacts/orbit-controls.json"
FITS = (0, 42, 3072)


def summarize(control=False):
    inventory = json.loads((CONTROLS if control else WEIGHTS).read_text())["files"]
    kind = "motion" if control else "orbit"
    runs = []
    for seed in FITS:
        source = HOME / f"{kind}_{seed}.pt"
        verify(sha(source) == inventory[str(source)]["sha256"], "Corrupt model")
        save = torch.load(source, map_location="cpu", weights_only=True)
        verify(
            save["data"] == DIGESTS and save["seed"] == seed and save["steps"] == 20000, "Training"
        )
        verify(save.get("motion_only", False) == control, "Objective mismatch")
        net = Contact()
        net.load_state_dict(save.pop("model"), strict=True)
        verify(net.response.tolist() == save["response"], "Kernel")
        verify(all(torch.isfinite(p).all() for p in net.parameters()), "Nonfinite model")
        verify(save["train"] == 798989 and save["validation"] == 89288, "Split")
        verify([z["step"] for z in save["log"]] == [1] + list(range(2500, 20001, 2500)), "Steps")
        size = sum(p.numel() for p in net.parameters())
        runs.append(dict(path=str(source), sha256=sha(source), parameters=size, **save))
    return runs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--control", action="store_true")
    args = cli.parse_args()
    runs = summarize(args.control)
    out = OUT / ("controls.json" if args.control else "models.json")
    value = json.dumps(runs, allow_nan=False, indent=2) + "\n"
    if args.write:
        with out.open("x") as f:
            f.write(value)
    else:
        verify(value == out.read_text(), "Training summary")
    for r in runs:
        print(r["seed"], r["parameters"], r["log"][-1]["validation"])
