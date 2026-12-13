"""Exercise the same image policy in four simulators on validation episodes.

One task assignment is used by the evaluator, never supplied to the planner.
Choose schedules using the combined score across tasks on this panel only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import DEFAULT_PREFIX, Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch
from fiber.shared.direct import SCHEDULES, make

from .data import SPAN, TASKS, check, digest

OUT = Path("results/shared/development")
BASE = Path("models/shared/plain_full_0.pt")
N = 64
INIT = 867254
SEED = 42
BATCH = 8


def spec(task):
    key = f"models/restricted/{task}_{DEFAULT_PREFIX[task]}.json"
    pin = json.loads(Path("benchmarks/artifacts/clear-models.json").read_text())["files"][key]
    check(digest(key) == pin["sha256"], "Restricted manifest changed")
    return json.loads(Path(key).read_text())


def starts(db, n=N):
    task = db.task
    d = spec(task)
    ep = db.episodes
    subset = np.array(d["validation"], dtype=int)
    check(
        len(set(subset)) == len(subset)
        and len(subset) >= N
        and np.isin(subset, ep.val).all()
        and not np.isin(subset, np.r_[ep.train, ep.test, ep.audit, ep.extra]).any(),
        "Task split",
    )
    rng = np.random.default_rng(INIT)
    source = rng.permutation(subset)[:N]
    offset = rng.integers(0, ep.lengths[source] - SPAN)
    return (ep.offsets[source] + offset)[:n]


def summarize(records):
    first = np.array([r["first_hit"] for r in records])
    solved = first > 0
    return dict(
        cases=len(first),
        solved=int(solved.sum()),
        capped=float(np.where(solved, first, 50).mean()),
        by={str(t): int((solved & (first <= t)).sum()) for t in (5, 10, 15, 20, 25, 30, 40, 50)},
    )


@torch.inference_mode()
def evaluate(policies, history, dest, smoke=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    check(len({p.meta["ckpt"] for p in policies.values()}) == 1, "Expected one set of weights")
    n = 2 if smoke else N
    for task in TASKS:
        with Archive(task) as db:
            case = starts(db, n)
            envs = []
            try:
                for _ in range(min(BATCH, n)):
                    envs.append(make_env(task))
                for name, policy in policies.items():
                    for have in history:
                        label = "past" if have else "cold"
                        target = dest / name / label / (task + ".json")
                        params = dict(
                            task=task,
                            seed=SEED,
                            init=INIT,
                            history=have,
                            variant=name,
                            n=n,
                            offset=SPAN,
                            budget=50,
                            batch=BATCH,
                            policy=policy.meta,
                            smoke=smoke,
                        )
                        if target.exists():
                            r = json.loads(target.read_text())
                            check(
                                r["config"] == params
                                and [x["row"] for x in r["records"]] == list(case),
                                "Unexpected existing run",
                            )
                            continue
                        records = []
                        for i in range(0, n, BATCH):
                            rows = case[i : i + BATCH]
                            items, _ = solve_batch(
                                policy,
                                db,
                                rows,
                                SEED + i,
                                d=SPAN,
                                budget=50,
                                commit=policy.step,
                                history=have,
                                save_actions=True,
                                pool=envs,
                            )
                            records.extend(items)
                        check([x["row"] for x in records] == list(case), "Attempt assignment")
                        summary = summarize(records)
                        save_result(target, dict(config=params, summary=summary, records=records))
                        print(
                            task,
                            name,
                            label,
                            summary["solved"],
                            summary["by"]["25"],
                            summary["capped"],
                            flush=True,
                        )
            finally:
                for e in envs:
                    close_env(e)


def run(model, device, modes, history, dest, smoke):
    check(not smoke or dest != OUT, "Smoke tests use scratch")
    policies = {name: make(model, device, name, smoke=smoke) for name in modes}
    flags = [False, True] if history == "both" else [history == "past"]
    evaluate(policies, flags, dest, smoke)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=BASE)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--modes", nargs="+", choices=SCHEDULES, default=list(SCHEDULES))
    cli.add_argument("--history", choices=["cold", "past", "both"], default="cold")
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--smoke", action="store_true")
    run(**vars(cli.parse_args()))
