"""Run the proposal study only on the 500 Push-T Pro development tasks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.pro_policy import SEARCHES
from fiber.evaluate import sha
from scripts.pro_panel import LOCK, OPTIONS, ROOT, SEEDS, identity, registry
from scripts.pro_replay import audit


def grade(method, seed):
    lock = json.loads(LOCK.read_text())
    lock.pop("time")
    if lock != registry():
        raise ValueError("Frozen network, cache or policy changed.")
    agent = identity(Path("models"), seed, True)
    root = ROOT / "dev"
    root.mkdir(exist_ok=True, parents=True)
    name = f"{method}{seed}"
    out = root / f"{name}.jsonl"
    trace = root / f"{name}_sensors.npz"
    receipt = root / f"{name}_receipt.json"
    policy = "experiments.pro_policy"
    options = f"{method},path={agent['path']},trace={trace},{OPTIONS}"
    cmd = [
        "-u",
        "-m",
        "jepa_dojo.pusht_pro.grade",
        "--policy",
        policy,
        "--policy-arg",
        options,
        "--split",
        "dev",
        "--tasks",
        "500",
        "--trained-on",
        "380k Push-T Pro play transitions, RGB renderings and actions",
        "--note",
        "Initial action proposals from the " + method + " control",
        "--out",
        str(out),
    ]
    if any(f.exists() for f in (out, trace, receipt)):
        raise FileExistsError(f"Results or receipt already exist for {name}.")
    with receipt.open("x") as f:
        json.dump(
            dict(
                agent=agent,
                command=["python", *cmd],
                lock=sha(LOCK),
                search=sha("experiments/pro_policy.py"),
                study=sha(__file__),
            ),
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    subprocess.run([sys.executable, *cmd], check=True)
    audit(name, "dev", proposal=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=SEARCHES,
        default=["uniform", "smooth", "static"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        for method in args.methods:
            grade(method, seed)
