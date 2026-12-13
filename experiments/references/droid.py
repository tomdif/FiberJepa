"""Pair the upstream DROID optimizers and Fiber on the sixteen curated clips."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from experiments.droid.analyze import FITS, check, quant, sha
from fiber.trajectory import metrics

from .analysis import BOOTSTRAP, DRAWS, INVENTORY, archive, as_csv, cost_report, paired
from .common import DROID, PLANNERS, check_checkpoint, load

FOLDER = Path("benchmarks/droid")
PANEL = "droid/panel/curated/paths.npz"


def native(root):
    with (FOLDER / "windows.csv").open() as f:
        rec = [r for r in csv.DictReader(f) if r["split"] == "curated"]
    check([int(r["episode"]) for r in rec] == list(range(16)), "Clip identity")
    floor = np.array([float(r["floor_m"]) for r in rec])
    base = np.array([[float(r[f"full_{seed}"]) for r in rec] for seed in FITS])
    check(np.all(floor > 0) and base.shape == (3, 16), "Curated panel")
    truth = None
    if root is not None:
        with np.load(archive(root, "droid-runs", PANEL), allow_pickle=False) as f:
            truth = f["truth"]
            check(
                np.array_equal(f["ids"][:, 0], np.arange(16)) and (f["ids"][:, 1] == 0).all(),
                "Camera",
            )
            check(np.array_equal(f["ids"][:, 3], [int(r["index"]) for r in rec]), "Grasp indices")
            for seed, values in zip(FITS, base, strict=True):
                measure = metrics(f[f"full_{seed}"], truth)
                check(
                    np.allclose(measure["floor"], floor, rtol=1e-10, atol=1e-10),
                    "Different reference",
                )
                check(np.allclose(measure["skill"], values, rtol=1e-10, atol=1e-10), "Fiber skill")
    return base, floor, truth


def read_solver(path, truth):
    meta = load(path)
    actions = path.with_suffix(".npz")
    check(meta["plan_sha256"] == sha(actions), "Solver action archive")
    with np.load(actions, allow_pickle=False) as f:
        planned = f["planned"]
    check(planned.shape == (3, 16, 36, 7) and planned.dtype == np.float32, "Plan dimensions")
    for run, u in zip(meta["planner_runs"], planned, strict=True):
        solves = run.pop("solves")
        check(len(solves) == 16, "Missing task")
        run["compute"] = cost_report(solves)
        m = metrics(u, truth)
        run["clip_skill"] = m["skill"].tolist()
        run["distance_m"] = m["frechet"].tolist()
        run["end_xyz_l1_m"] = m["end_l1"].astype(float).tolist()
    return quant(dict(**meta, sha256=sha(path)))


def report(x, floor):
    return dict(
        n_clips=16,
        n_repeat_clips=x.size,
        mean_skill=float(x.mean()),
        fit_means=x.reshape(3, -1).mean(1).tolist(),
        median_of_clip_means=float(np.median(x.reshape(-1, 16).mean(0))),
        pooled_skill=float((x.reshape(-1, 16).mean(0) * floor).sum() / floor.sum()),
        mean_distance_m=float(((1.0 - x) * floor).mean()),
        positive_repeats=int((x > 0).sum()),
    )


def evaluate(runs, root, *, families=DROID, archive_key="solver-droid"):
    base, floor, truth = native(root)
    actions = {"fiber": base}
    stats = {"fiber": report(base, floor)}
    changes = {}
    keys = set()
    expected = load(INVENTORY / "droid-runs.json")["files"]["results/" + PANEL]["sha256"]
    if archive_key is not None:
        inventory = load(INVENTORY / (archive_key + ".json"))["files"]
    for name in families:
        fits = []
        for seed in FITS:
            path = f"references/droid/{name}/seed{seed}.json"
            keys.add(path)
            if root is not None:
                runs[path] = read_solver(root / path, truth)
            m = runs[path]
            if archive_key is not None:
                check(m["sha256"] == inventory["results/" + path]["sha256"], "Solver record")
                check(
                    m["plan_sha256"] == inventory["results/" + path[:-4] + "npz"]["sha256"],
                    "Action digest",
                )
            check(m["panel_sha256"] == expected, "Curated file")
            repeated = []
            for run, planner in zip(m["planner_runs"], PLANNERS, strict=True):
                check_checkpoint(run["release"], "droid", name, seed, planner)
                a = run["aggregate"]
                skill = np.array(run["clip_skill"])
                distance = np.array(run["distance_m"])
                check(
                    run["compute"]["cases"] == 16 and skill.shape == distance.shape == (16,),
                    "Trials",
                )
                check(
                    np.allclose((1 - skill) * floor, distance, rtol=1e-7, atol=1e-8),
                    "Skill definition",
                )
                check((distance >= 0).all() and np.isfinite(skill).all(), "Invalid skill")
                for actual, label in ((skill, "skill_mean"), (distance, "model"), (floor, "floor")):
                    check(abs(float(actual.mean()) - a[label]) < 1.2e-8, "Optimizer score differs")
                repeated.append(skill)
            fits.append(np.stack(repeated))
        x = np.stack(fits)
        actions[name] = x
        stats[name] = report(x, floor)
        delta = base.mean(0) - x.mean((0, 1))
        changes[name] = paired(delta, np.arange(16))
        changes[name]["leave_one_clip_out_range"] = [
            float(op((delta.sum() - delta) / 15.0)) for op in (min, max)
        ]
    check(set(runs) == keys, "Solver cells differ")
    records = []
    for j in range(16):
        r = dict(clip=j, reference_motion_m=round(float(floor[j]), 10))
        for name, x in actions.items():
            r[name + "_mean"] = round(float(x[..., j].mean()), 9)
            for seed, scores in zip(FITS, x, strict=True):
                if name == "fiber":
                    r[f"fiber_{seed}"] = round(float(scores[j]), 9)
                else:
                    for planner, score in zip(PLANNERS, scores, strict=True):
                        r[f"{name}_{seed}_p{planner}"] = float(score[j])
        records.append(r)
    summary = dict(methods=stats, fiber_minus_reference=changes, draws=DRAWS, pcg64=BOOTSTRAP)
    print("droid", {name: round(v["mean_skill"], 5) for name, v in stats.items()})
    return {
        "reference-runs.json": runs,
        "reference-clips.csv": as_csv(records),
        "reference-summary.json": quant(summary),
    }
