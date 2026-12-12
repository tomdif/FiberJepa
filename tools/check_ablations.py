"""Pair Push-T Pro development outcomes while preserving the three fits per task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_pro import REGISTRY_SHA256, ROOT, SEEDS, audit_run, check_file, read, require
else:
    from check_pro import REGISTRY_SHA256, ROOT, SEEDS, audit_run, check_file, read, require

ARMS = ("trim", "static", "uniform", "smooth", "ctrl")
PROPOSALS = ("static", "uniform", "smooth")
DEADLINES = (25, 30, 50)
BOOTSTRAP_SEED = 41317
DRAWS = 20000


def observations(root: Path = ROOT, traces: Path | None = None):
    folder = root / "benchmarks/pusht-pro"
    check_file(folder / "lock.json", REGISTRY_SHA256)
    lock = read(folder / "lock.json")
    data = {}
    for arm in ARMS:
        rows = []
        path = folder / "dev" if arm == "trim" else folder / "controls/dev"
        for i, seed in enumerate(SEEDS):
            label = f"{arm}{seed}"
            proposal = arm in PROPOSALS
            policy = "experiments.pro_policy" if proposal else "fiber.pro.policy"
            result = audit_run(path, label, policy=policy, traces=traces)
            model = lock["models"][i]
            if arm != "trim":
                receipt = read(path / f"{label}_receipt.json")
                cmd = receipt["command"]
                require(cmd[cmd.index("--split") + 1] == "dev", f"{label} split")
                require(cmd[cmd.index("--policy") + 1] == policy, f"{label} policy")
                require(cmd[cmd.index("--policy-arg") + 1] == result["policy_arg"], f"{label} args")
                if proposal:
                    require(receipt["lock"] == REGISTRY_SHA256, f"{label} registry")
                    require(receipt["agent"] == model, f"{label} checkpoint")
                    check_file(root / "experiments/pro_policy.py", receipt["search"])
                    check_file(root / "scripts/pro_study.py", receipt["study"])
                else:
                    model = receipt["agent"]
                    require(model["path"] == f"models/pro_control_{seed}.pt", f"{label} weights")
                    require(model["step"] == 19999 and not model["match"], f"{label} fit")
                    require(receipt["policy"] == lock["code"], f"{label} frozen source")
                    require(receipt["grade"] == lock["upstream"], f"{label} grader")
            prefix = f"{arm}," if proposal else ""
            recipe = f"{prefix}path={model['path']},trace=results/pro/dev/{label}_sensors.npz,{lock['options']}"
            if label == "trim0":
                # The first revision specified only the detector radius and trace.
                # Verify the actual defaults in the fixed policy below.
                check_file(root / "fiber/pro/policy.py", lock["code"]["fiber/pro/policy.py"])
                recipe = "trace=results/pro/dev/trim0_sensors.npz,trim=42"
            require(result["policy_arg"] == recipe, f"{label} settings")
            rows.append(read(path / f"{label}_audit.json")["at"])
        data[arm] = np.array(rows, dtype=np.int32)
    return data


def outcomes(array):
    success = array > 0
    metrics = {"solved": success, **{f"within_{t}": success & (array <= t) for t in DEADLINES}}
    metrics["commands"] = np.where(success, array, 300)
    return {name: value.astype(np.int32) for name, value in metrics.items()}


def paired(base, alternative):
    """For success use full minus control in points. For cost use control minus full."""
    nseeds, tasks = base["commands"].shape
    per_task = np.stack([(base[k] - alternative[k]).sum(axis=0) for k in base], axis=1)
    factors = np.array([-1 if k == "commands" else 100 for k in base]) / nseeds
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    per_draw = np.empty((DRAWS, len(factors)))
    for start in range(0, DRAWS, 250):
        block = per_draw[start : start + 250]
        # Each sample contains whole tasks. Fits are fixed, repeated measurements.
        idx = rng.integers(0, tasks, size=(len(block), tasks))
        block[:] = per_task[idx].mean(axis=1) * factors
    ci = np.quantile(per_draw, [0.025, 0.975], axis=0)
    point = per_task.mean(axis=0) * factors
    return {
        k: {"estimate": round(float(point[i]), 6), "ci95": ci[:, i].round(6).tolist()}
        for i, k in enumerate(base)
    }


def summarize(data):
    metrics = {arm: outcomes(data[arm]) for arm in ARMS}
    report = {}
    for arm, m in metrics.items():
        report[arm] = {
            "successes_by_seed": m["solved"].sum(axis=1).tolist(),
            **{k: int(v.sum()) for k, v in m.items() if k != "commands"},
            "mean_commands": round(float(m["commands"].mean()), 6),
        }
        if arm != "trim":
            report[arm]["full_advantage"] = paired(metrics["trim"], m)
    return {
        "tasks": data["trim"].shape[1],
        "seeds": list(SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "resamples": DRAWS,
        "unit": "development task",
        "arms": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="Optional directory containing dev/ NPZ files")
    parser.add_argument("--out", type=Path, help="Write a fresh analysis to a new JSON file")
    args = parser.parse_args()
    report = summarize(observations(traces=args.traces))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        reference = ROOT / "benchmarks/pusht-pro/controls/summary.json"
        require(report == read(reference), "Inconsistent Push-T Pro development analysis")
    for arm, values in report["arms"].items():
        print(
            f"dev {arm:<8}  {values['solved']}/1500    by 25 {values['within_25']:>4}   "
            f"mean {values['mean_commands']:.2f} commands"
        )


if __name__ == "__main__":
    main()
