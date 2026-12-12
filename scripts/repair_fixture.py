"""Additional application study only. Reuse the frozen sensor and scoring code."""

import argparse
import time
from pathlib import Path

import cv2
import torch

from fiber.evaluate import save_result, sha
from fiber.multi.calibration import Adapted
from fiber.multi.repair import Precise
from scripts.fixture import Completion, stats, trial


def run(split, seed, mode, episodes, conditions, offset=0):
    t = time.monotonic()
    for condition in conditions:
        file = Path("results/fixture") / split / f"v3_8_{mode}_{seed}_{condition}.json"
        file.parent.mkdir(exist_ok=True, parents=True)
        rows = []
        policy = Adapted(Precise(8, seed, mode, 0.008))
        w = Completion(policy, 0.008)
        for task in range(1, 6):
            for i in range(offset, episodes + offset):
                s = dict(dev=370000000, check=470000000)[split] + task * 100000 + i
                rows.append(trial(w, s, task, 8, condition, True))
            print(
                condition,
                mode,
                task,
                len(rows),
                stats(rows),
                round(time.monotonic() - t, 1),
                flush=True,
            )
        save_result(
            file,
            dict(
                split=split,
                condition=condition,
                count=8,
                mode=mode,
                n=len(rows),
                seed=seed,
                policy=policy.meta,
                source=sha(__file__),
                repair=sha("fiber/multi/repair.py"),
                threshold=0.008,
                adapt=True,
                summary=stats(rows),
                outcomes=rows,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", nargs="+", choices=["clean", "combined"], default=["clean"])
    p.add_argument("--mode", choices=["fiber", "linear"], default="fiber")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=["dev", "check"], default="dev")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(**vars(p.parse_args()))
