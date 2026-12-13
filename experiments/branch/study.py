"""Register the two live evaluations before either population is run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from experiments.paarbench.arena import REVISION
from experiments.transfer.records import read, require, sha, write

from .audit import DOC
from .fit import MODES
from .opening import controller
from .panel import batches, validate
from .run import OUT, run
from .targets import CONTROL
from .validation import SEEDS

LOCK = DOC / "registration.json"
COMMON = ("bank", "open_embed", "open_point", "open_direct", "embed")
FRESH = COMMON + ("open_single", "open_motion", "open_instant", "open_branch", "point", "direct")
PILOT = (
    "bank",
    "embed",
    "motion",
    "single",
    "direct",
    "branch",
    "instant",
    "point",
    "open_embed",
    "open_direct",
    "open_point",
)
ARMS = {"fresh": FRESH, "public": COMMON, "pilot": PILOT}
PRIMARY = ("bank", "open_direct", "open_point")
BOOT = 28739405
DRAWS = 40000
WIDTH = 1.0 - 0.05 / len(PRIMARY)
HOME = Path("experiments/branch")


def schedule(kind):
    return [
        (tag, s)
        for tag in ARMS[kind]
        for s in (SEEDS[:1] if tag == "bank" or kind == "pilot" else SEEDS)
    ]


def specification(weights=False):
    paths = [
        DOC / "protocol.md",
        DOC / "practice.json",
        DOC / "validation.csv",
        DOC / "validation.json",
        DOC / "panel.json",
        DOC.parent / "segments.json",
        DOC.parent / "upstream.csv",
        DOC.parent / "turns/panel.json",
        DOC.parent / "frozen-first.csv",
    ]
    paths.extend(
        HOME / (k + ".py")
        for k in (
            "arena",
            "audit",
            "dataset",
            "fit",
            "fork",
            "opening",
            "opportunity",
            "panel",
            "policy",
            "practice",
            "run",
            "selection",
            "study",
            "targets",
            "validation",
            "results",
        )
    )
    paths.extend(Path("fiber/branch") / (k + ".py") for k in ("model", "bank", "features"))
    paths.extend(Path("fiber/orbit") / (k + ".py") for k in ("model", "planner", "vision"))
    paths.extend(
        Path(s)
        for s in (
            "fiber/pro/model.py",
            "experiments/orbit/arena.py",
            "experiments/turns/geometry.py",
            "experiments/turns/segments.py",
            "experiments/paarbench/arena.py",
            "experiments/paarbench/references.py",
            "experiments/paarbench/analyze_frozen.py",
            "experiments/transfer/records.py",
        )
    )
    ledgers = [
        Path("benchmarks/artifacts") / (k + ".json")
        for k in ("branch-models", "branch-points", "orbit-controls")
    ]
    paths.extend(ledgers)
    rec = {
        k: v["sha256"]
        for file in ledgers
        for k, v in read(file)["files"].items()
        if k.startswith("models/branch/") or k == "models/orbit/motion_0.pt"
    }
    require(len(rec) == 43, "Expected 21 selectors plus one fixed dynamics model")
    if weights:
        for k, v in rec.items():
            require(sha(Path(k)) == v, "Different weight or fitting receipt")
        for s in SEEDS:
            records = [read(Path(f"models/branch/{t}_{s}.json")) for t in (*MODES, *CONTROL)]
            for k in ("parameters", "steps", "training", "receipt", "batch", "setup", "seed"):
                require(all(c[k] == records[0][k] for c in records), "Mismatched " + k)
    validate(read(DOC / "panel.json"))
    return dict(
        revision=REVISION,
        weights=rec,
        inputs={str(p): sha(p) for p in paths},
        schedule={k: list(map(list, schedule(k))) for k in ("fresh", "public")},
        tasks={k: sum(len(q) for _, _, q in batches(k)) for k in ("fresh", "public")},
        primary=["open_embed", *PRIMARY],
        seed=BOOT,
        draws=DRAWS,
        width=WIDTH,
    )


def check(weights=False):
    reg = read(LOCK)
    require(specification(weights) == reg["design"], "Branch registration")
    return reg


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("action", choices=("check", "register", "collect", "replay"))
    c.add_argument("--study", choices=("public", "fresh"), default="fresh")
    c.add_argument("--device", default="cuda")
    c.add_argument("--out", type=Path, default=OUT)
    c.add_argument("--worker", type=int, default=0)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--weights", action="store_true")
    args = c.parse_args()
    if args.action == "register":
        require(
            not LOCK.exists() and all(not (OUT / k).exists() for k in ("fresh", "public")),
            "Already started",
        )
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=specification(True)))
    if args.action in ("register", "check"):
        check(args.weights)
        print("Verified", sha(LOCK))
        return
    check(True)
    require(0 <= args.worker < args.workers, "Allocation")
    for j, (tag, fit) in enumerate(schedule(args.study)):
        if j % args.workers != args.worker:
            continue
        check(True)
        print("Begin", args.study, tag, fit, datetime.now(timezone.utc).isoformat(), flush=True)
        run(
            args.study, tag, fit, args.out, args.device, args.action == "replay", factory=controller
        )
    check(True)


if __name__ == "__main__":
    main()
