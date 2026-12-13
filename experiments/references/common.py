"""Pure-data checks for the checkpoint rerun archives."""

from __future__ import annotations

import json

import numpy as np

from experiments.droid.analyze import check
from scripts.get_hweights import INFO

SEEDS = (42, 43, 44)
PLANNERS = (1, 2, 3)
DROID = ("hjepa_l2", "hwm_l2", "lewm", "hjepa_l2_lr001")


def dump(path, data):
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    check(
        all(f"/{prefix}/" not in encoded for prefix in ("root", "Users", "home")),
        "Host path in evidence",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check(path.read_text() == encoded, f"Changed record {path}")
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(encoded)


def load(path):
    return json.loads(path.read_text())


def check_checkpoint(meta, task, family, seed, planner=None):
    variant = family.removesuffix("_lr001")
    key = f"{task}_{variant}"
    prefix = f"{task}/{key}/seed{seed}/"
    check(
        meta["env"] == task and meta["model"] == variant and meta["seed"] == seed,
        "Wrong model cell",
    )
    check(meta["planner_seed"] == (planner if planner is not None else seed), "Planner seed")
    check(meta["revision"] == INFO["revision"], "Unrecognized revision")
    check(meta["checkpoint"] == INFO["files"][prefix + key + "_object.ckpt"], "Wrong weights")
    check(meta["normalizer"] == INFO["files"][prefix + "normalizer.pt"], "Preprocessing mismatch")
    check(meta["limit"] is None and meta["parameters"] > 0, "Unfinished runs cannot be pooled")
    if task == "droid":
        check(meta["secondary"] == (family != variant), "Mislabeled solver")
        if variant == "hjepa_l2":
            check(meta["solver_lr"] == [0.01, 0.01 if family != variant else 0.3], "Rate")


def validate_solve(sequence):
    check(len(sequence) > 0, "Missing solve")
    for r in sequence:
        check(
            set(r)
            == {"level", "horizon", "num_samples", "n_iters", "wall_clock", "wall_clock_per_env"},
            "Solver fields",
        )
        check(r["horizon"] > 0 and r["num_samples"] > 0 and len(r["n_iters"]) == 1, "Invalid solve")
        check(
            r["n_iters"][0] > 0 and len(r["wall_clock_per_env"]) == 1,
            "Invalid solver iteration count",
        )
        for duration in (r["wall_clock"], *r["wall_clock_per_env"]):
            check(np.isfinite(duration) and duration >= 0, "Bad timing")
