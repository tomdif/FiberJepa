import argparse
from pathlib import Path

import torch

from fiber.data import EVAL_SEEDS, TASKS
from fiber.evaluate import evaluate
from fiber.lewm import LeWMPolicy, files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", nargs="+", choices=TASKS)
    p.add_argument("--splits", nargs="+", default=["lewm", "official"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--offset", type=int, default=25)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--limit", type=int)
    opt = p.parse_args()
    torch.set_num_threads(2)
    for task in opt.task:
        if opt.fetch:
            print(task, files(task), flush=True)
            continue
        for split in opt.splits:
            for seed in EVAL_SEEDS if split == "official" else [42]:
                p = LeWMPolicy(
                    task, device=opt.device, seed=seed, samples=opt.samples, iters=opt.iters
                )
                tag = (
                    "lewm"
                    if (opt.samples, opt.iters) == (300, 30)
                    else f"lewm{opt.samples}x{opt.iters}"
                )
                path = Path(
                    f"results/{task}/{tag}_d{opt.offset}_b{opt.budget}_{split}_e{seed}.json"
                )
                print(path, flush=True)
                evaluate(
                    p,
                    task,
                    split=split,
                    seed=seed,
                    n=opt.limit,
                    d=opt.offset,
                    budget=opt.budget,
                    history=False,
                    batch=opt.batch or (10 if task in ("reacher", "cube") else 100),
                    record=path,
                )
                del p


if __name__ == "__main__":
    main()
