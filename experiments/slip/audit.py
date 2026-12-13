"""Verify grouped forecast errors and quantify changes in decodability."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.statistics import intervals
from experiments.transfer.records import read, require, sha, write

from .data import BATCH as BATCH_SIZE
from .data import FRICTION, HELD, LEARN, TEACHER
from .fit import BATCH, COLUMNS, STEPS, restore
from .model import MODES
from .probe import AHEAD, OFFSETS, REPORT, TIMES

ASSETS = Path("benchmarks/artifacts")
SUMMARY = REPORT.with_name("contrasts.json")
SETS = (
    ("shear", "pressure"),
    ("shear", "visual"),
    ("shear", "motion"),
    ("label", "shear"),
    ("pressure", "visual"),
    ("visual", "static"),
)


def confirm_models(folder, manifest):
    receipt = None
    for name in MODES:
        path = folder / f"{name}_0.pt"
        require(sha(path) == manifest[f"models/slip/{path.name}"]["sha256"], "Weight")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        require(ck["steps"] == STEPS and ck["batch"] == BATCH, "Schedule")
        require(ck["columns"] == list(COLUMNS) and len(ck["history"]) == 16, "Diagnostics")
        require(ck["training"] == list(LEARN) and ck["seed"] == 0, "Training split")
        require(ck["teacher"] == sha(TEACHER), "Base model")
        for key, value in ck["modules"].items():
            require(sha(Path(__file__).with_name(f"{key}.py")) == value, "Training code")
        require(receipt is None or receipt == ck["receipt"], "Unmatched training batches")
        receipt = ck["receipt"]
        net = restore(path, "cpu", name)
        require(sum(p.numel() for p in net.parameters()) == 93647, "Parameter count")
        require(all(torch.isfinite(p).all() for p in net.parameters()), "Nonfinite weight")


def check(data):
    models = read(ASSETS / "slip-fits.json")["files"]
    practice = read(ASSETS / "slip-practice.json")["files"]
    require(data["practice"] == practice["data/slip/index.json"]["sha256"], "Data")
    require(data["calibration"] == list(LEARN[-64:]) and data["held"] == list(HELD), "Split")
    require(data["offsets"] == list(OFFSETS) and data["fit"] == 0, "Selection")
    require(list(data["probe"]) == list(MODES), "Models")
    n = len(HELD) * BATCH_SIZE * len(FRICTION)
    for k in MODES:
        require(data["checkpoints"][k] == models[f"models/slip/{k}_0.pt"]["sha256"], "Model")
        for t in TIMES:
            a = data["probe"][k][str(t)]
            squared = np.asarray(a["mse_by_group"])
            require(squared.shape == (len(HELD),) and squared.min() >= 0, "Group errors")
            require(abs(1 - squared.mean() / np.var(FRICTION) - a["r2"]) < 1e-10, "Score")
            require(a["n"] == n and 0 <= a["mae"] <= np.sqrt(squared.mean()) + 1e-10, "MAE")
    for k in ("tempo", *MODES, "forget"):
        for t in AHEAD:
            a = data["motion"][k][str(t)]
            means = np.asarray(a["by_grip"])
            require(a["count"] == n * len(OFFSETS), "Window count")
            pooled = [a["combined"], a["center_px"], a["angle_deg"]]
            require(means.shape == (5, 3) and means.min() >= 0, "Error table")
            require(np.allclose(means.mean(0), pooled, rtol=0, atol=1e-9), "Average")
            require(abs(a["combined"] - np.mean(a["combined_by_group"])) < 1e-9, "Group mean")
    return models


def estimate(data):
    rows = {}
    columns = []

    def add(key, delta):
        require(delta.shape == (len(HELD),), "Length")
        columns.append(delta)
        rows[key] = dict(
            mean=float(delta.mean()), greater=int((delta > 0).sum()), smaller=int((delta < 0).sum())
        )

    for first, second in SETS:

        def skill(name):
            return 1 - np.asarray(data["probe"][name]["21"]["mse_by_group"]) / np.var(FRICTION)

        add(first + "__" + second + "/r2", skill(first) - skill(second))
        for t in AHEAD:

            def motion(name, step=t):
                return np.asarray(data["motion"][name][str(step)]["combined_by_group"])

            add(first + "__" + second + f"/error{t}", motion(first) - motion(second))
    bounds = intervals(np.stack(columns, 1), [0.95] * len(columns), 50000, 72934510)
    for item, ci in zip(rows.values(), bounds, strict=True):
        item["interval95"] = ci
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    record = read(REPORT)
    models = check(record)
    if args.models:
        confirm_models(args.models, models)
    contrasts = estimate(record)
    if args.out:
        write(args.out, contrasts)
    else:
        require(read(SUMMARY) == contrasts, "Changed comparisons")
    for a in [
        "shear__pressure/r2",
        "shear__visual/r2",
        "shear__visual/error1",
        "shear__visual/error9",
    ]:
        print(a, contrasts[a])
