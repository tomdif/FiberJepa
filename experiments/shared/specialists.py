"""Descriptive controls for the joint-policy pilot, never used for its training.

One baseline changes just the separately trained NeuralFiber weights and their
configuration per environment. The other includes every specialist design
used in our standard native runs. Neither is a shared controller.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import torch

from experiments.performance.covered import native
from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch
from fiber.neural import NeuralPolicy
from scripts.native import standard

from .data import SPAN, TASKS, check
from .develop import BATCH, INIT, OUT, SEED, N, starts, summarize


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    for task in TASKS:
        models = {
            "separate": NeuralPolicy(f"models/neural_{task}_0.pt", device="cuda"),
            "specialist": native() if task == "pusht" else standard(task, "cuda", 0),
        }
        with Archive(task) as db:
            case = starts(db)
            envs = []
            try:
                for _ in range(BATCH):
                    envs.append(make_env(task))
                for name, policy in models.items():
                    for have in (False, True):
                        label = "past" if have else "cold"
                        target = OUT / name / label / (task + ".json")
                        params = dict(
                            task=task,
                            seed=SEED,
                            init=INIT,
                            history=have,
                            variant=name,
                            n=N,
                            offset=SPAN,
                            budget=50,
                            batch=BATCH,
                            policy={**policy.meta, "commit": SPAN},
                            smoke=False,
                        )
                        if target.exists():
                            packet = json.loads(target.read_text())
                            check(
                                packet["config"] == json.loads(json.dumps(params)),
                                "Existing control changed",
                            )
                            continue
                        records = []
                        for i in range(0, N, BATCH):
                            rows = case[i : i + BATCH]
                            items, _ = solve_batch(
                                policy,
                                db,
                                rows,
                                SEED + i,
                                d=SPAN,
                                budget=50,
                                commit=SPAN,
                                history=have,
                                save_actions=True,
                                pool=envs,
                            )
                            records.extend(items)
                        check([x["row"] for x in records] == list(case), "Wrong start")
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


if __name__ == "__main__":
    run()
