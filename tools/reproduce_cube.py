# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#    "torch==2.7.1", "torchvision==0.22.1", "numpy==2.2.6", "loguru",
#    "gymnasium==1.2.3", "h5py", "scipy", "hdf5plugin", "tqdm", "rich",
#    "mujoco==3.14.0", "dm_control==1.0.47", "pygame", "pymunk==7.2.0",
#    "shapely", "ogbench==1.2.1", "opencv-python-headless==4.12.0.88",
#    "omegaconf", "pyyaml", "requests",
# ]
# [tool.uv.sources]
# torch = [{ index = "cpu", marker = "sys_platform == 'linux'"}]
# torchvision = [{ index = "cpu", marker = "sys_platform == 'linux'"}]
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Re-run a published single-cube result on the CPU from a clean clone.

Examples from the checkout root with Git, uv and a working MuJoCo renderer:
    uv run --python 3.11 tools/reproduce_cube.py
    uv run --python 3.11 tools/reproduce_cube.py --seed 0 42 3072
Use --offline within a prepared Python environment to forbid asset downloads.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SEEDS = (0, 42, 3072)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def summarize(rows, old):
    check(len(rows) == len(old) == 50, "Expected all 50 public starts")
    first, original = [], []
    for i, (item, ref) in enumerate(zip(rows, old, strict=True)):
        for k, other in (("row", "task_index"), ("episode", "source_episode"), ("start", "start")):
            check(item[k] == int(ref[other]), "Different evaluation inputs")
        hit = item["first_hit"]
        check(item["row"] == i and 0 <= hit <= 30 and bool(hit) == item["success"], "Invalid grade")
        first.append(hit)
        original.append(int(ref["first_hit"]))
    changes = [
        dict(index=i, recorded=a, here=b)
        for i, (a, b) in enumerate(zip(original, first, strict=True))
        if a != b
    ]
    return dict(
        solved=sum(x > 0 for x in first),
        recorded=sum(x > 0 for x in original),
        at15=sum(0 < x <= 15 for x in first),
        same_outcomes=sum(bool(x) == bool(y) for x, y in zip(first, original, strict=True)),
        same_first=50 - len(changes),
        changed_steps=changes,
    )


def prepare(offline):
    from scripts.get_hjepa import FILES
    from tools import artifacts, checkout

    path = HERE / "research"
    (checkout.validate if offline else checkout.checkout)("H-JEPA", path)
    models = artifacts.catalog()["standard-models"]
    if not offline:
        artifacts.fetch(models, HERE, None)
    artifacts.check_installed(HERE, models)
    panel = HERE / "data/hjepa" / FILES["cube"][0]
    if offline:
        check(panel.is_file(), "Missing public Cube panel")
    sys.path.insert(0, str(path / "H-JEPA"))


def run(seed, report):
    import cv2
    import mujoco
    import numpy as np
    import torch

    from scripts.native_h import run as evaluate

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder = HERE / "benchmarks/hjepa"
    native = json.loads((folder / "native.json").read_bytes())["cube"][str(seed)]
    target = native["policy"]
    path = HERE / f"models/neural_cube_{seed}.pt"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == target["ckpt"], "Wrong weights")
    # The original runner expects fixed paths. Use a private output tree
    # so the experiment cannot overwrite the archived results or a prior run.
    (HERE / "data").mkdir(exist_ok=True)
    print(f"Running fit {seed} in the released Cube evaluator on CPU", flush=True)
    with tempfile.TemporaryDirectory(prefix="cube-") as scratch:
        work = Path(scratch)
        for name in ("data", "research", "models"):
            (work / name).symlink_to(HERE / name, target_is_directory=True)
        with contextlib.chdir(work):
            evaluate("cube", seed, 5, "cpu", "review")
            result = json.loads(Path(f"results/native_h/cube/review_s{seed}.json").read_bytes())
    check({**result["policy"], "device": target["device"]} == target, "Different planning settings")
    check(
        result["policy"]["device"] == "cpu" and result["commit"] == 10 and result["budget"] == 30,
        "Run settings",
    )
    check(result["task_file_sha256"] == native["task_file_sha256"], "Different task file")
    # Only compare with the recorded first hits after new trials have finished.
    with (folder / "native.csv").open() as f:
        ref = [
            r for r in csv.DictReader(f) if r["task"] == "cube" and int(r["training_seed"]) == seed
        ]
    score = summarize(result["outcomes"], ref)
    print(
        f"Fit {seed} · {target['parameters']:,} parameters · {score['solved']}/50 by 30 "
        f"({score['recorded']}/50 recorded) · {score['at15']}/50 by 15 · "
        f"{score['same_first']}/50 identical first-hit times",
        flush=True,
    )
    if score["changed_steps"]:
        print("First-hit differences", score["changed_steps"])
    if report:
        report.mkdir(exist_ok=True, parents=True)
        dest = report / f"cube-cpu-{seed}.json"
        payload = dict(
            seed=seed,
            summary=score,
            system=platform.system(),
            machine=platform.machine(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=str(np.__version__),
            mujoco=str(mujoco.__version__),
            opencv=str(cv2.__version__),
            result=result,
        )
        with dest.open("x") as f:
            f.write(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    return score["same_outcomes"] == 50


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=[0])
    p.add_argument("--report", type=Path, help="New directory for local JSON with trajectories")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    check(HERE == Path.cwd(), "Run from the repository root")
    check(len(set(args.seed)) == len(args.seed), "Repeat fit")
    if args.report:
        check(
            not any((args.report / f"cube-cpu-{s}.json").exists() for s in args.seed),
            "Refusing to overwrite a report",
        )
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    sys.path.insert(0, str(HERE))
    prepare(args.offline)
    checks = [run(seed, args.report) for seed in args.seed]
    if not all(checks):
        raise SystemExit("At least one success/failure label differs from the archive")


if __name__ == "__main__":
    main()
