import argparse

import torch

from fiber.push import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--modes", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--save")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    train(
        seed=a.seed,
        steps=a.steps,
        bs=a.bs,
        device=a.device,
        save=a.save or f"models/push_{a.seed}.pt",
        hidden=a.hidden,
        modes=a.modes,
        max_steps=a.max_steps,
    )


if __name__ == "__main__":
    main()
