"""Freeze all paths, sources, model identities and contrasts before validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .policies import METHODS, PRIMARY, weights
from .reference import SEEDS, SOLVERS
from .sources import DOC, check, digest, require, write
from .trial import FITS

LOCK = DOC / "lock.json"
UPSTREAM = "3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7"
LIMITS = (10, 15, 20, 25, 30)
CONTRASTS = (
    ("original", 15),
    ("hjepa_l4", 15),
    ("fixed", 10),
    ("inverse", 10),
    ("original", 30),
)
DRAWS, BOOT = 50000, 401738
FILES = [
    *[
        f"experiments/stride/{name}.py"
        for name in (
            "sources",
            "panel",
            "phase",
            "control",
            "trial",
            "sweep",
            "reference",
            "confirm",
            "policies",
            "lock",
        )
    ],
    *[
        f"scripts/{name}.py"
        for name in ("reference_h", "native_h", "run_hjepa", "get_hweights", "get_hjepa")
    ],
    "scripts/hjepa_weights.json",
    *[f"fiber/{name}.py" for name in ("neural", "evaluate", "hbench", "data")],
    *[str(DOC / name) for name in ("protocol.md", "panels.json", "development.json")],
]
EXTERNAL = [
    "h_jepa/planning_eval.py",
    "h_jepa/config/eval/cube_l4.yaml",
    "h_jepa/config/eval/cube_flat.yaml",
    "stable_worldmodel/world.py",
    "stable_worldmodel/envs/ogbench/cube_env.py",
    "stable_worldmodel/solver/gd.py",
]
REPO = Path("research/H-JEPA")


def fingerprint(upstream=REPO):
    check(json.loads((DOC / "panels.json").read_text()))
    source = {name: digest(name) for name in FILES}
    published = {}
    for archive in ("standard-models", "cube-controls"):
        name = Path(f"benchmarks/artifacts/{archive}.json")
        published.update(json.loads(name.read_text())["files"])
    checkpoints = {weights(arm, seed) for arm in METHODS for seed in FITS}
    return dict(
        source=source,
        upstream=UPSTREAM,
        external={name: digest(upstream / name) for name in EXTERNAL},
        weights={p: published[p]["sha256"] for p in sorted(checkpoints)},
        primary=PRIMARY,
        methods=list(METHODS),
        fits=list(FITS),
        references=list(SOLVERS),
        reference_seeds=list(SEEDS),
        contrasts=[list(c) for c in CONTRASTS],
        limits=list(LIMITS),
        draws=DRAWS,
        bootstrap=BOOT,
    )


def verify():
    record = json.loads(LOCK.read_text())
    require(record == fingerprint(), "Registered study changed")
    for name, key in record["weights"].items():
        require(digest(name) == key, "Different fit")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--upstream", type=Path, default=REPO)
    args = cli.parse_args()
    if args.write:
        write(LOCK, fingerprint(args.upstream))
    else:
        verify()
    print(digest(LOCK))
