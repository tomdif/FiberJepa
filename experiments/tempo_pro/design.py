"""Fixed public tasks and model provenance for the Tempo transfer check."""

from __future__ import annotations

from pathlib import Path

from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha

ROOT = Path("benchmarks/tempo-pro")
LOCK = ROOT / "lock.json"
TRACES = Path("results/tempo-pro")
PRO = Path("benchmarks/pusht-pro/lock.json")
TEMPO = Path("benchmarks/tempo/lock.json")
CONTOUR = Path("benchmarks/contour/lock.json")
SPLITS = {"dev": "a59d7b7b2901", "test": "3ccbb0b6d3c8"}
ARMS = ("contour", "no_routes", "pose_only", "tempo")
STEPS = 300
COUNT = 500
CAPS = (16, 20, 25, 30, 35, 40, 50, 60, 75, 100, 150, 200, 300)
POLICY = "experiments.tempo_pro.policy"
TRAIN = "Synthetic RGB play and practice on varying shapes and cameras from Fiber-JEPA"
NOTE = "Full image-based replanning with a 25-command opening followed by rolling recovery"
SOURCE = [
    Path("experiments/tempo_pro") / f"{f}.py" for f in ("__init__", "design", "run", "policy")
]


def key(split, seed, arm):
    return f"{split}_{arm}_{seed}"


def configuration():
    # Verify all sources that determine an action, including the archived dependencies.
    files = {}
    for lock in (TEMPO, CONTOUR, PRO):
        spec = read(lock)
        for name, digest in spec["code" if lock == PRO else "files"].items():
            if name.startswith("fiber/"):
                require(sha(name) == digest, f"Changed controller {name}")
                files[name] = digest
    files.update({str(f): sha(f) for f in [*SOURCE, ROOT / "protocol.md", TEMPO, PRO, CONTOUR]})
    weights = {}
    for lock in (TEMPO, CONTOUR):
        for name, meta in read(lock)["models"].items():
            if name.startswith(
                (
                    "models/school/tempo_inverse_",
                    "models/school/tempo_time_",
                    "models/aimed_",
                    "models/poseonly_",
                    "models/contour_",
                )
            ):
                weights[name] = meta["sha256"]
    require(len(weights) == 5 * len(SEEDS), "Checkpoint registry")
    return dict(
        files=files,
        weights=weights,
        upstream=read(PRO)["upstream"],
        splits=SPLITS,
        seeds=list(SEEDS),
        arms=list(ARMS),
        caps=list(CAPS),
        primary=0,
        steps=STEPS,
        policy=POLICY,
        episode_count=COUNT,
        training=TRAIN,
        note=NOTE,
    )
