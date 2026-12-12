import argparse
from pathlib import Path

import torch

from fiber.data import SEEDS
from fiber.evaluate import evaluate
from fiber.grid import GridPolicy, train_grid

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["fourroom", "tworoom"])
    p.add_argument("--seeds", nargs="+", default=SEEDS, type=int)
    p.add_argument("--mode", choices=["fiber", "geometry"], default="fiber")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args()
    for seed in args.seeds:
        torch.set_num_threads(2)
        file = Path(f"models/grid_{args.task}_{seed}.pt")
        if args.train:
            train_grid(args.task, seed)
        if not args.eval:
            continue
        torch.set_num_threads(1)
        prob = GridPolicy(file, mode=args.mode)
        if args.task == "tworoom":
            for split in args.splits:
                for ev in (0, 1, 42) if split == "official" else [42]:
                    out = f"results/tworoom/grid_{args.mode}_d100_s{seed}_{split}_e{ev}.json"
                    evaluate(
                        prob,
                        args.task,
                        split=split,
                        seed=ev,
                        batch=args.batch,
                        d=100,
                        budget=150,
                        history=False,
                        record=out,
                    )
        else:
            from fiber.hbench import evaluate_h

            out = f"results/hjepa/fourroom/{args.mode}_s{seed}.json"
            evaluate_h(prob, args.task, seed=seed, batch=args.batch, record=out)
