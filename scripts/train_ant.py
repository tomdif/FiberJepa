import argparse

from fiber.ant import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out")
    train(**vars(p.parse_args()))
