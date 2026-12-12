import argparse

import torch

from fiber.data import EVAL_SEEDS, TASKS
from fiber.evaluate import evaluate
from fiber.neural import NeuralPolicy

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--strength", type=float, default=0.6)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--tag", default="neural")
    p.add_argument("--limit", type=int)
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--no-history", action="store_false", dest="history")
    p.add_argument("--offset", type=int, default=25)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--commit", type=int, default=25)
    o = p.parse_args()
    torch.set_num_threads(2)
    pol = NeuralPolicy(o.path, o.device, o.horizon, o.strength, o.iters)
    for split in o.splits:
        for seed in EVAL_SEEDS if split == "official" else [42]:
            out = f"results/{o.task}/{o.tag}_s{pol.meta['seed']}_{split}_e{seed}.json"
            print(out, flush=True)
            evaluate(
                pol,
                o.task,
                split=split,
                seed=seed,
                n=o.limit,
                d=o.offset,
                budget=o.budget,
                commit=o.commit,
                history=o.history,
                batch=o.batch,
                record=out,
            )
