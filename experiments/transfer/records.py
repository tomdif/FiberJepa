"""Portable scoring, file and task identities used by the runner and offline audit."""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .design import (
    ANGLE,
    BODIES,
    BOOT_RNG,
    BUDGET,
    CAMERAS,
    CHUNK,
    DRAWS,
    HOLD,
    METHODS,
    POSITION,
    PROPOSAL_RNG,
    RNG,
    SEEDS,
    STEPS,
    VIEWS,
    N,
    planar,
    validate,
    wrap,
)

BASE = Path("benchmarks/transfer")
PANEL = BASE / "cases.csv"
LOCK = BASE / "lock.json"
RAW = Path("results/transfer")
PRO = Path("benchmarks/pusht-pro/lock.json")
SOURCE = [
    "experiments/pro_policy.py",
    *[
        f"experiments/transfer/{s}.py"
        for s in ("__init__", "design", "planners", "scene", "records", "run", "preflight")
    ],
    str(BASE / "protocol.md"),
    str(PANEL),
    str(PRO),
]
HEADER = "task,start_p_x,start_p_y,start_com_x,start_com_y,start_theta,goal_p_x,goal_p_y,goal_com_x,goal_com_y,goal_theta"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open("x") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_cases():
    rows = np.loadtxt(PANEL, dtype=np.float32, delimiter=",", skiprows=1)
    require(np.array_equal(rows[:, 0], np.arange(N)), "Task order changed")
    table = rows[:, 1:].reshape(N, 2, 5)
    validate(table)
    return table


def conditions():
    yield from itertools.product(SEEDS, METHODS, BODIES, VIEWS)


def key(seed, method, body, view):
    return f"{body}_{view}_{method}_s{seed}"


def design():
    return {
        "n": N,
        "rng": RNG,
        "planner_rng": PROPOSAL_RNG,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "shapes": {k: v.description() for k, v in BODIES.items()},
        "cameras": {k: asdict(v) for k, v in CAMERAS.items()},
        "commands": STEPS,
        "budgets": BUDGET,
        "chunk": CHUNK,
        "trim": 42,
        "hold": HOLD,
        "max_com_error": POSITION,
        "max_radians": ANGLE,
        "resamples": DRAWS,
        "bootstrap_rng": BOOT_RNG,
        "primary": "joint",
        "comparisons": ["smooth", "chord"],
        "trials": N * len(list(conditions())),
    }


def inputs():
    lock = read(PRO)
    for f, checksum in lock["code"].items():
        if f.startswith("fiber/"):
            require(sha(f) == checksum, f"Original model or search changed in {f}")
    return {
        "files": {f: sha(f) for f in SOURCE},
        "pro": lock,
        "design": design(),
    }


def pose_errors(table, shape, poses):
    """Reconstruct mass centers from logged origins, using double precision."""
    p = poses.astype(np.float64)
    target = table[:, None, 1, 2:].astype(np.float64)
    center = p[..., :2] + planar(BODIES[shape].com, p[..., 2])
    pos = np.linalg.norm(center - target[..., :2], axis=-1)
    angle = np.abs(wrap(p[..., 2] - target[..., 2]))
    return pos, angle
