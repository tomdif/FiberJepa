"""Check the Push-T Pro public-task receipts without importing a simulator or PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_SHA256 = "783ccd05985ae9122e822503fa54351814b3b56df3e59b0589006776e05083a9"
TASK_SETS = {"dev": "a59d7b7b2901", "test": "3ccbb0b6d3c8"}
SEEDS = (0, 42, 3072)


def require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def check_file(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    require(digest == expected, f"{path} failed the SHA-256 check")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_run(
    folder: Path, label: str, *, traces: Path | None = None, policy: str = "fiber.pro.policy"
) -> dict[str, Any]:
    split = folder.name
    audit = read(folder / f"{label}_audit.json")
    result_file = folder / f"{label}.jsonl"
    check_file(result_file, audit["result_sha"])
    score = read(result_file)
    require(score == audit["score"] and audit["redone"] is True, f"{label} replay mismatch")
    require(score["policy"] == policy, f"{label} unexpected policy")
    require(score["split"] == split and score["task_set"] == TASK_SETS[split], f"{label} task set")
    require(score["tasks"] == 500 and score["time_limit"] == 300, f"{label} protocol changed")
    require(score["sim"] == "warp-active" and not score["stopped_early"], f"{label} grader")
    require(score["nonfinite_actions"] == 0 and score["privileged"] == [], f"{label} grader flags")
    steps = audit["at"]
    require(len(steps) == 500, f"{label} incomplete task list")
    require(all(type(t) is int and (t == -1 or 10 <= t <= 300) for t in steps), f"{label} hits")
    misses = [i for i, t in enumerate(steps) if t < 0]
    require(misses == audit["misses"], f"{label} inconsistent misses")
    solved = [step for step in steps if step > 0]
    require(len(solved) / 500 == score["solved"], f"{label} inconsistent solution count")
    require(audit["action_steps"] == (300 if misses else max(steps)), f"{label} action length")
    require(statistics.median(solved) == score["steps_to_solve_median"], f"{label} median")
    for deadline, count in audit["by_deadline"].items():
        require(sum(t <= int(deadline) for t in solved) == count, f"{label} deadline {deadline}")
    if traces is not None:
        check_file(traces / split / f"{label}_sensors.npz", audit["trace_sha"])
    return score


def check(
    root: Path = ROOT,
    *,
    weights: bool = False,
    upstream: bool = False,
    traces: Path | None = None,
) -> None:
    path = root / "benchmarks" / "pusht-pro"
    lock_file = path / "lock.json"
    check_file(lock_file, REGISTRY_SHA256)
    lock = read(lock_file)
    for name, expected in lock["code"].items():
        check_file(root / name, expected)
    if upstream:
        for name, expected in lock["upstream"].items():
            check_file(root / "research/jepa-dojo/jepa_dojo/pusht_pro" / name, expected)
    require(lock["primary"] == 0 and len(lock["models"]) == len(SEEDS), "registry seeds")
    first = audit_run(path / "dev", "dev0", traces=traces)
    require(first["solved"] == 499 / 500, "original development score changed")
    print("dev   original    499/500    before trimming")
    for seed, model in zip(SEEDS, lock["models"], strict=True):
        require(model["path"] == f"models/pro_{seed}.pt", f"seed {seed} checkpoint name")
        if weights:
            check_file(root / model["path"], model["sha"])
        dev = audit_run(path / "dev", f"trim{seed}", traces=traces)
        require(dev["solved"] == 1.0, f"seed {seed} revised development score")
        label = f"test{seed}"
        score = audit_run(path / "test", label, traces=traces)
        receipt = read(path / "test" / f"{label}_receipt.json")
        require(receipt["lock"] == REGISTRY_SHA256 and receipt["agent"] == model, f"{label} model")
        require(receipt["policy"] == lock["code"], f"{label} code version")
        require(receipt["grade"] == lock["upstream"], f"{label} grader version")
        command = receipt["command"]
        recipe = (
            f"path={model['path']},trace=results/pro/test/{label}_sensors.npz,{lock['options']}"
        )
        require(command[command.index("--policy-arg") + 1] == recipe == score["policy_arg"], label)
        require(command[command.index("--split") + 1] == "test", f"{label} split argument")
        require(
            datetime.fromisoformat(score["when"]) > datetime.fromisoformat(lock["time"]),
            f"{label} unexpected date order",
        )
        require(score["solved"] == 1.0, f"{label} solution count changed")
        median = score["steps_to_solve_median"]
        print(f"test  seed {seed:>4}   500/500    median {median:g} commands")
    print("Verified 500 distinct test tasks repeated across three trained models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="check the three files in models/")
    parser.add_argument("--upstream", action="store_true", help="check the local grader sources")
    parser.add_argument("--traces", type=Path, help="root containing dev/ and test/ replay bundles")
    check(**vars(parser.parse_args()))
