"""Public, familiar LeWM draws with the fixed shared decision rule.

The public panel is useful for regression tests. It cannot select a rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch
from fiber.shared.planner import make as prior
from fiber.shared.policy import controller

from .develop import summarize
from .feedback import BATCH, Feedback, simulate
from .peer import CACHE, pinned, runtime
from .plain import DEFAULT
from .practice import initialize
from .published import COHORTS
from .transcript import EVAL, FITS, ROOT, TASKS, check, read

NO_HISTORY = "unseen_history"


def agent(task, kind, seed, device, db):
    if kind == "e5":
        runtime()
        item = next(r for r in pinned()["training_seeds"] if r["seed"] == seed)
        return Feedback(item, task, db, device, CACHE)
    if kind == "paths":
        return prior(DEFAULT / f"shared_full_{seed}.pt", device, "paths")
    return controller(DEFAULT / f"tracker_shared_full_{seed}_local.pt", device)


def without_history(policy, db, envs, e, path):
    rows = db.episodes.public(100, e, 25)
    config = dict(
        task=db.task,
        policy=policy.meta,
        offset=25,
        budget=50,
        n=len(rows),
        history=False,
        panel=NO_HISTORY,
        batch=BATCH,
        seed=e,
        smoke=False,
    )
    if path.exists():
        raw = read(path)
        check(raw["config"] == config and [r["row"] for r in raw["records"]] == list(rows), "Stale")
        return
    records = []
    for i in range(0, len(rows), BATCH):
        items, _ = solve_batch(
            policy,
            db,
            rows[i : i + BATCH],
            e + i,
            commit=5,
            history=False,
            save_actions=True,
            pool=envs,
        )
        records.extend(items)
    check(np.array_equal(rows, [r["row"] for r in records]), "Wrong rows")
    save_result(path, dict(config=config, records=records, summary=summarize(records)))
    print(db.task, policy.meta["seed"], NO_HISTORY, e, len(records), flush=True)


@torch.inference_mode()
def run(kinds, seeds, tasks, device, dest):
    initialize()
    for task in tasks:
        envs = []
        try:
            with Archive(task) as db:
                for _ in range(BATCH):
                    envs.append(make_env(task))
                for kind in kinds:
                    for seed in seeds:
                        policy = agent(task, kind, seed, device, db)
                        check(policy.step == 5 and policy.meta["seed"] == seed, "Schedule")
                        if kind == "shared":
                            out = dest / f"tracker_shared_full_{seed}_local" / "primary" / task
                        elif kind == "paths":
                            out = dest / f"shared_full_{seed}" / "paths" / task
                        else:
                            out = dest / f"e5_{seed}" / "feedback" / task
                        if kind != "e5":
                            for label, group in COHORTS.items():
                                for e in group:
                                    simulate(
                                        policy, db, envs, e, label, out / f"{label}_{e}.json", False
                                    )
                        # The original E5 results for both COHORTS are in
                        # shared-feedback. Add the history-free rerun only.
                        for e in EVAL:
                            without_history(policy, db, envs, e, out / f"{NO_HISTORY}_{e}.json")
                        del policy
        finally:
            for e in envs:
                close_env(e)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--kinds", choices=("shared", "paths", "e5"), nargs="+", default=["shared", "paths"]
    )
    p.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dest", type=Path, default=ROOT / "public")
    args = p.parse_args()
    if "e5" in args.kinds and len(args.kinds) > 1:
        p.error("Use a separate --kinds e5 process so its deterministic runtime loads before CUDA")
    run(**vars(args))
