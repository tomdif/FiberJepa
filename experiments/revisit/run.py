"""Evaluate the already fixed Space controller on all seven original cohorts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from experiments.orbit.checkpoints import FITS
from experiments.orbit.evaluate import batch
from experiments.orbit.study import read
from experiments.paarbench.analyze_frozen import PANELS
from experiments.paarbench.frozen import BASE
from experiments.paarbench.references import cases, verify
from experiments.paarbench.registry import HERE, sha
from experiments.turns.run import controller
from experiments.turns.study import LOCK as PREVIOUS
from experiments.turns.study import check as space

OUT = Path("results/revisit")
FOLDER = HERE / "revisit"
LOCK = FOLDER / "lock.json"
ARMS = ("space", "motion")
ROOT = Path("experiments/revisit")


def plan(weights=False):
    verify(
        sha(PREVIOUS) == "3b0c1bd0309b3820d6dc98112200e688b3a1b43fe797424ac6607b9445670179",
        "Earlier schedule",
    )
    parent = space(weights)
    files = [
        PREVIOUS,
        HERE / "frozen-first.csv",
        HERE / "upstream.csv",
        HERE / "segments.json",
        FOLDER / "protocol.md",
        *[ROOT / k for k in ("__init__.py", "run.py", "audit.py")],
    ]
    return dict(
        benchmark=parent["benchmark"],
        files={str(f.resolve().relative_to(Path.cwd())): sha(f) for f in files},
        checkpoint_files=parent["models"],
        arms=list(ARMS),
        fits=list(FITS),
        panels={p: len(cases(p)) for p in PANELS},
        endpoints=[25, 100],
        schedule=[[t, i] for i in FITS for t in ARMS],
    )


def check(weights=False):
    design = plan(weights)
    verify(design == read(LOCK)["design"], "Source mismatch")
    return design


def run(tag, fit, root, replay, device):
    verify(tag in ARMS and fit in FITS, "Missing from schedule")
    directory = root / tag
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(BASE.resolve()), str(Path.cwd()))),
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    command = [
        ".venv/bin/python",
        "-m",
        "experiments.orbit.arena",
        "test",
        "--fit",
        str(fit),
        "--out",
        str(directory.resolve()),
        "--tag",
        tag,
    ]
    if replay:
        subprocess.run([*command, "--replay"], cwd=BASE, env=env, check=True)
        return
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as child:
        try:
            n = batch(child, 50, controller(tag, fit, device))
            verify(child.wait() == 0, "Incomplete simulation")
        except BaseException:
            child.terminate()
            raise
    print("Completed", tag, fit, n, "new batches", flush=True)
    verify(len(list(directory.glob(f"*_s{fit}.json"))) == 21, "Batch count")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "check", "run", "replay"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    if args.action == "register":
        verify(not OUT.exists() and not args.root.exists(), "Existing result folder")
        record = dict(utc=datetime.now(timezone.utc).isoformat(), design=plan(True))
        with LOCK.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    design = check(args.action == "run")
    print("Verified", sha(LOCK), flush=True)
    if args.action in ("run", "replay"):
        for tag, fit in design["schedule"]:
            run(tag, fit, args.root, args.action == "replay", args.device)
            check()


if __name__ == "__main__":
    main()
