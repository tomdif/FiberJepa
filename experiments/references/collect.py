"""Normalize solver output for release without directories or model objects.

This command requires PyYAML in addition to the core dependencies. It is
run on the files produced by scripts/reference_h.py. The public numeric
archive can be checked without this step or any model dependencies.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.droid.analyze import FITS, check, sha
from fiber.trajectory import metrics
from scripts.get_hweights import BEST

from .common import DROID, PLANNERS, SEEDS, check_checkpoint, dump, load, validate_solve


def config(directory, task, family, sources):
    import yaml

    path = directory / "eval_config.yaml"
    raw = yaml.safe_load(path.read_text())
    flat = yaml.safe_load((sources / f"{task}_flat.yaml").read_text())
    variant = "flat" if family == "lewm" else family.split("_")[-1]
    method = yaml.safe_load((sources / f"{task}_{variant}.yaml").read_text())
    for compare in [flat, method]:
        check(raw["eval"] == compare["eval"], "Evaluation arguments changed")
        world = compare["world"].copy()
        world["num_envs"] = raw["eval"]["num_eval"]
        check(raw["world"] == world, "World arguments changed")
    check(raw["seed"] == int(directory.name[4:]), "Wrong planner seed")
    solver = method["solver"]
    levels = solver["solvers"].values() if "solvers" in solver else (solver,)
    for level in levels:
        if level.get("seed") == "${seed}":
            level["seed"] = raw["seed"]
    check(raw["solver"] == solver, "Solver differs from source settings")
    for key in ("hierarchical_plan_config", "plan_config"):
        check(raw.get(key) == method.get(key), "Planning configuration mismatch")
    return raw


def one(directory, task, family, sources):
    import yaml

    from scripts.get_hjepa import FILES

    release = load(directory / "release.json")
    check_checkpoint(release, task, family, int(directory.name[4:]))
    cfg = config(directory, task, family, sources)
    file, digest = FILES[task]
    check(cfg["load_eval_trajs_path"].endswith(file), "Different task panel")
    summary = yaml.safe_load((directory / "metrics.yaml").read_text())
    n = cfg["eval"]["num_eval"]
    check(n == 50 and summary["chunk_size"] == 1, "Unexpected aggregation")
    chunks = sorted((directory / "chunks").glob("tasks*.json"))
    expected = [f"tasks_{i:03d}-{i + 1:03d}.json" for i in range(n)]
    check([p.name for p in chunks] == expected, "Missing or additional tasks")
    rows = []
    compute = []
    for i, path in enumerate(chunks):
        data = load(path)
        for key in (
            "episode_successes",
            "steps_to_success",
            "loaded_eval_original_lengths",
            "wall_clock_to_success",
        ):
            check(len(data[key]) == 1, "Unexpected chunk length")
            x, y = data[key][0], summary[key][i]
            check(x == y or (np.isnan(x) and np.isnan(y)), "Chunk and aggregate differ")
        ok = data["episode_successes"][0]
        first = data["steps_to_success"][0]
        elapsed = data["wall_clock_to_success"][0]
        check(data["success_rate"] == int(ok) * 100, "Rate mismatch")
        if not ok:
            check(np.isnan(first) and np.isnan(elapsed), "Unexpected failure sentinel")
        else:
            check(
                float(first).is_integer() and 0 < first <= cfg["eval"]["eval_budget"],
                "Unexpected first hit",
            )
        compute.extend(data["solve_records"])
        validate_solve(data["solve_records"])
        rows.append(
            dict(
                task=i,
                success=ok,
                first_hit=int(first) if ok else None,
                recorded_length=int(data["loaded_eval_original_lengths"][0]),
                wall_clock_to_success=elapsed if ok else None,
                evaluation_time=data["evaluation_time"],
                solves=data["solve_records"],
            )
        )
    check(load(directory / "planning_compute.json") == compute, "Inconsistent solver calls")
    check(
        np.isclose(100 * np.mean([r["success"] for r in rows]), summary["success_rate"]),
        "Aggregate rate",
    )
    keep = ("eval", "world", "solver", "hierarchical_plan_config", "plan_config")
    return dict(
        release=release,
        panel=file,
        task_sha256=digest,
        config={k: cfg[k] for k in keep if k in cfg},
        rows=rows,
        chunk_sha256=[sha(p) for p in chunks],
    )


def episode(directory, family, seed, planner, truth, grasp):
    meta = load(directory / "release.json")
    check_checkpoint(meta, "droid", family, seed, planner)
    plans = []
    solves = []
    for i in range(len(truth)):
        source = directory / f"ep_{i}"
        data = torch.load(source / "actions.pt", map_location="cpu", weights_only=True)
        check(np.array_equal(data["gt"].numpy(), truth[i]), "Demonstration changed")
        check(data["grasp_pos"] == grasp[i], "Different grasp index")
        u = data["planned"].numpy()
        check(u.shape == (36, 7) and u.dtype == np.float32, "Expected 36 float32 commands")
        plans.append(u)
        compute = load(source / "planning_compute.json")
        validate_solve(compute)
        solves.append(compute)
    planned = np.stack(plans)
    with (directory / "eval.csv").open(encoding="utf-8") as f:
        (log,) = list(csv.DictReader(f))
    stats = metrics(planned, truth)
    targets = {
        k: float(log["frechet/" + k])
        for k in ("model", "floor", "skill", "skill_mean", "skill_median_weighted")
    }
    for k, y in (("skill_mean", "skill"), ("model", "frechet"), ("floor", "floor")):
        check(abs(targets[k] - stats[y].mean()) < 1e-8, f"Upstream score differs for {k}")
    return dict(release=meta, solves=solves, aggregate=targets), planned


def collect_droid(source, destination, family):
    paths = source / "droid/panel/curated/paths.npz"
    with np.load(paths, allow_pickle=False) as f:
        truth = f["truth"]
        grasp = f["ids"][:, 3]
    check(len(truth) == 16, "Curated panel required")
    folder = source / "hjepa/reference/droid" / family
    out = destination / "droid" / family
    out.mkdir(parents=True, exist_ok=True)
    for seed in FITS:
        plans = []
        rows = []
        for planner in PLANNERS:
            path = folder / f"seed{seed}" / f"p{planner}"
            row, planned = episode(path, family, seed, planner, truth, grasp)
            plans.append(planned)
            rows.append(row)
        file = out / f"seed{seed}.npz"
        values = np.stack(plans)
        if file.exists():
            with np.load(file, allow_pickle=False) as f:
                check(np.array_equal(f["planned"], values), "Plans changed")
        else:
            with file.open("xb") as f:
                np.savez_compressed(f, planned=values)
        dump(
            file.with_suffix(".json"),
            dict(planner_runs=rows, panel_sha256=sha(paths), plan_sha256=sha(file)),
        )
        print(family, seed, np.mean([r["aggregate"]["skill_mean"] for r in rows]), flush=True)


def main(task, model, source, destination, repository, seeds):
    if task == "droid":
        for family in model or DROID:
            check(family in DROID, "Unknown DROID family")
            collect_droid(source, destination, family)
        return
    for family in model or [BEST[task]]:
        check(family in (BEST[task], "lewm", "hwm_l3"), "Unknown model")
        for seed in seeds or SEEDS:
            path = source / "hjepa/reference" / task / family / f"seed{seed}"
            out = destination / task / family / f"seed{seed}.json"
            pack = one(path, task, family, repository / "h_jepa/config/eval")
            dump(out, pack)
            print(task, family, seed, sum(r["success"] for r in pack["rows"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=[*BEST, "droid"])
    p.add_argument("--model", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--repository", type=Path, default=Path("research/H-JEPA"))
    p.add_argument("--source", type=Path, default=Path("results"))
    p.add_argument("--destination", type=Path, default=Path("results/references"))
    main(**vars(p.parse_args()))
