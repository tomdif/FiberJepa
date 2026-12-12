import argparse

from fiber.pathflow import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--bs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--full", action="store_true")
    p.add_argument("--save")
    train(**vars(p.parse_args()))
