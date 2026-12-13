"""Precommit the controller comparison and check every source before each run."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.paarbench.references import verify
from experiments.paarbench.registry import HERE, sha
from experiments.paarbench.registry import LOCK as PARENT
from experiments.paarbench.registry import check as parent

from .checkpoints import CONTROLS, FITS, OUT, WEIGHTS
from .evaluate import ROOT, run

LOCK = OUT / "lock.json"
ARMS = ("rim", "locked", "motion", "standard")


def read(path):
    return json.loads(path.read_text())


def definition():
    files = [
        OUT / "protocol.md",
        OUT / "models.json",
        WEIGHTS,
        CONTROLS,
        OUT / "controls.json",
        PARENT,
        HERE / "segments.json",
        HERE / "frozen-first.csv",
        HERE / "upstream.csv",
        Path("fiber/pro/model.py"),
        Path("experiments/transfer/records.py"),
        *(
            Path("fiber/orbit") / (n + ".py")
            for n in ("__init__", "model", "planner", "reposition", "vision")
        ),
        *(
            Path("experiments/orbit") / (n + ".py")
            for n in (
                "__init__",
                "arena",
                "data",
                "fit",
                "evaluate",
                "checkpoints",
                "study",
                "audit",
            )
        ),
        *(
            Path("experiments/paarbench") / (n + ".py")
            for n in ("arena", "frozen", "registry", "references", "paired", "analyze_frozen")
        ),
    ]
    previous = parent()
    models = {**read(WEIGHTS)["files"], **read(CONTROLS)["files"]}
    verify(
        set(models)
        == {f"models/orbit/{kind}_{fit}.pt" for fit in FITS for kind in ("motion", "orbit")},
        "Release",
    )
    return dict(
        benchmark=previous["benchmark"],
        targets=previous["targets"],
        files={str(p): sha(p) for p in files},
        models={p: d["sha256"] for p, d in models.items()},
        arms=list(ARMS),
        fits=list(FITS),
        primary=["rim", "locked"],
        schedule=[
            (dict(fit=fit, arm=tag)) for i, fit in enumerate(FITS) for tag in ARMS[i:] + ARMS[:i]
        ],
    )


def check(weights=False):
    design = definition()
    verify(read(LOCK)["design"] == design, "Registered experiment changed")
    if weights:
        for name, digest in design["models"].items():
            verify(sha(Path(name)) == digest, name)
    return design


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "check", "run", "replay"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    if args.mode == "seal":
        verify(not LOCK.exists() and not (args.root / "test").exists(), "Study already exists")
        with LOCK.open("x") as f:
            json.dump(
                dict(utc=datetime.now(timezone.utc).isoformat(), design=definition()), f, indent=2
            )
            f.write("\n")
    design = check(weights=args.mode in ("run", "seal"))
    print("Verified", sha(LOCK), flush=True)
    if args.mode in ("seal", "check"):
        return
    for cell in design["schedule"]:
        check(weights=args.mode == "run")
        print(datetime.now(timezone.utc).isoformat(), cell, flush=True)
        run("test", cell["fit"], args.device, args.root, cell["arm"], args.mode == "replay")


if __name__ == "__main__":
    main()
