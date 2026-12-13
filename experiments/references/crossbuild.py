"""Compare the alternate DROID planner on two CUDA builds at identical inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.droid.analyze import FITS, check, sha
from fiber.trajectory import metrics

from .analysis import archive, cost_report
from .common import PLANNERS, check_checkpoint, load
from .droid import FOLDER, PANEL, native

NAME = "hjepa_l2_lr001"
RUNS = {
    "rtx": ("solver-droid", "references", "2.7.1+cu128"),
    "a100": ("droid-crossbuild", "crossbuild", "2.7.1+cu126"),
}
OUT = FOLDER / "crossbuild.json"


def batch(root, tag, seed, truth):
    bundle, directory, build = RUNS[tag]
    stem = f"{directory}/droid/{NAME}/seed{seed}"
    path = archive(root, bundle, stem + ".json")
    predictions = archive(root, bundle, stem + ".npz")
    meta = load(path)
    check(
        meta["plan_sha256"] == sha(predictions) and meta["panel_sha256"] == sha(root / PANEL),
        "Inputs",
    )
    with np.load(predictions, allow_pickle=False) as f:
        plans = f["planned"]
    check(plans.shape == (3, 16, 36, 7) and plans.dtype == np.float32, "Plans")
    scores = []
    budgets = []
    for planner, run, actions in zip(PLANNERS, meta["planner_runs"], plans, strict=True):
        release = run["release"]
        check_checkpoint(release, "droid", NAME, seed, planner)
        check(release.pop("torch") == build, "Wrong build")
        budget = cost_report(run["solves"])
        check(budget["cases"] == 16, "Clip count")
        for item in budget["by_level"].values():
            item.pop("recorded_seconds")
        budgets.append((budget, release))
        skill = metrics(actions, truth)["skill"]
        check(abs(skill.mean() - run["aggregate"]["skill_mean"]) < 1.2e-8, "Optimizer mean")
        scores.append(skill)
    return plans, np.stack(scores), budgets


def summarize(a, b, x, y):
    check(a.shape == b.shape == (*x.shape, 36, 7) and x.shape == y.shape, "Matched plans")
    check(all(np.isfinite(z).all() for z in (a, b, x, y)), "Nonfinite values")
    diff = np.abs(a.astype(float) - b)
    return dict(
        plans=int(x.size),
        entries=int(a.size),
        different_entries=int((a != b).sum()),
        changed_plans=int((a != b).any((-1, -2)).sum()),
        max_absolute_command=float(diff.max()),
        max_absolute_xyz_increment_m=float(diff[..., :3].max()),
        mean_skill_rtx=round(float(x.mean()), 12),
        mean_skill_a100=round(float(y.mean()), 12),
        signed_delta=round(float((y - x).mean()), 12),
        max_absolute_skill_difference=round(float(np.abs(y - x).max()), 12),
    )


def grade(root):
    _, _, truth = native(root)
    rows = []
    table = {}
    for seed in FITS:
        a, x, u = batch(root, "rtx", seed, truth)
        b, y, v = batch(root, "a100", seed, truth)
        check(u == v, "Changed solver, weights, normalizer or budget")
        rows.append((a, b, x, y))
        table[str(seed)] = summarize(a, b, x, y)
    return dict(
        method=NAME,
        builds={k: v[-1] for k, v in RUNS.items()},
        by_fit=table,
        pooled=summarize(*(np.stack(seq) for seq in zip(*rows, strict=True))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = grade(args.root)
    if args.write:
        with OUT.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    check(result == load(OUT), "Reproduction changed")
    print(result["pooled"])
