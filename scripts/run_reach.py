import argparse

import torch

from fiber.data import SEEDS
from fiber.reach import panel, train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--mode", choices=["fiber", "linear", "coast"], default="fiber")
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--landing", action="store_true")
    p.add_argument("--duration", type=int, default=15)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--tag")
    p.add_argument("--no-history", action="store_false", dest="history")
    p.add_argument("--offset", type=int, default=25)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=5)
    args = vars(p.parse_args())
    torch.set_num_threads(2)
    do_train = args.pop("train")
    bs = args.pop("bs")
    steps = args.pop("steps")
    for seed in args.pop("seeds"):
        if do_train:
            train(seed, steps, bs, args["device"])
        else:
            panel(f"models/reach_{seed}.pt", **args)
