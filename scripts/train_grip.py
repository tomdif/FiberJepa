import argparse

from fiber.multi.grip import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12500)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bs", type=int, default=1536)
    p.add_argument("--save")
    train(**vars(p.parse_args()))
