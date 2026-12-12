import argparse

import torch

from fiber.push import run_panel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument(
        "--mode",
        choices=["fiber", "unprojected", "raw", "uniform", "inverse", "linear"],
        default="fiber",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=1900)
    p.add_argument("--penalty", type=float, default=0.08)
    p.add_argument("--slack", type=float, default=0)
    p.add_argument("--bound", type=float, default=1)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--tag")
    p.add_argument("--edge", action="store_true")
    p.add_argument("--startup", type=float, default=0)
    p.add_argument("--offset", type=int, default=25)
    p.add_argument("--commit", type=int, default=25)
    p.add_argument("--no-history", action="store_false", dest="history")
    args = p.parse_args()
    torch.set_num_threads(2)
    run_panel(**vars(args))


if __name__ == "__main__":
    main()
