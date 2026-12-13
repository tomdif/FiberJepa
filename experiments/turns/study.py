"""Register an independent replication with PAARBench segments from unused sources."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.orbit.checkpoints import FITS
from experiments.orbit.study import LOCK as ORBIT
from experiments.orbit.study import check as previous
from experiments.orbit.study import read
from experiments.paarbench.references import verify
from experiments.paarbench.registry import sha

from .run import OUT, run
from .segments import FOLDER, PANEL, SHAPES, TEST, N, panel

LOCK = FOLDER / "lock.json"
PRACTICE = (
    "rim",
    "split",
    "across",
    "interior",
    "inertia",
    "centered",
    "shift",
    "turn",
    "duplicate",
    "space",
    "quiet",
    "feedback",
    "light",
    "neutral",
)
ACTIVE = "space"
ARMS = ("rim", "split", "inertia", "space", "motion")
PRIMARY = (ACTIVE, "rim", 100)
DRAWS = 20000
SEED = 27805478
CAPS = (25, 100)
CONTRASTS = (
    (ACTIVE, "rim"),
    ("inertia", "rim"),
    ("split", "rim"),
    ("inertia", "split"),
    (ACTIVE, "inertia"),
    (ACTIVE, "motion"),
)


def plan():
    parent = previous()
    verify(
        sha(ORBIT) == "5d37ef4adac3c73e726147deb35951823f583af78e616bcc03f6edb1d198235a", "Orbit"
    )
    panel()
    paths = [
        ORBIT,
        PANEL,
        FOLDER / "protocol.md",
        FOLDER / "practice.csv",
        FOLDER / "practice.json",
        FOLDER / "forecast.json",
        FOLDER.parents[1] / "artifacts/turns-practice.json",
        *(
            Path("experiments/turns") / (stem + ".py")
            for stem in (
                "__init__",
                "study",
                "run",
                "segments",
                "geometry",
                "patience",
                "feedback",
                "simulator",
                "audit",
                "forecast",
                "trace",
            )
        ),
    ]
    return dict(
        benchmark=parent["benchmark"],
        models=parent["models"],
        files={
            **parent["files"],
            **{str(p.resolve().relative_to(Path.cwd())): sha(p) for p in paths},
        },
        arms=list(ARMS),
        fits=list(FITS),
        shapes=list(SHAPES),
        sources=N * TEST * len(SHAPES),
        attempts=N * TEST * len(SHAPES) * len(ARMS) * len(FITS),
        caps=list(CAPS),
        primary=list(PRIMARY),
        contrasts=[list(pair) for pair in CONTRASTS],
        resamples=DRAWS,
        pcg64=SEED,
        schedule=[[fit, tag] for j, fit in enumerate(FITS) for tag in ARMS[j:] + ARMS[:j]],
    )


def check(weights=False):
    design = plan()
    verify(read(LOCK)["design"] == design, "Study changed")
    if weights:
        for f, h in design["models"].items():
            verify(sha(Path(f)) == h, f)
    return design


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "verify", "run", "replay"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    if args.action == "register":
        for folder in (args.root, OUT):
            verify(not (folder / "reserve").exists(), "Trials already exist")
        with LOCK.open("x") as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), design=plan()), f, indent=2)
            f.write("\n")
    design = check(args.action in ("run", "register"))
    print("Verified", sha(LOCK), flush=True)
    if args.action in ("run", "replay"):
        for fit, tag in design["schedule"]:
            print("Begin", tag, fit, flush=True)
            run("reserve", tag, fit, args.root, args.device, replay=args.action == "replay")
            check()
            print("Complete", tag, fit, flush=True)


if __name__ == "__main__":
    main()
