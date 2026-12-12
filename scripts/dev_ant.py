"""Non-official navigation development tasks from the validation archive."""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from fiber.ant import ROOT, AntPolicy, save_map
from fiber.hbench import evaluate_h


def cases(route, n):
    # Use distant, previously visited points, sampled by visual route
    # length only. XY labels solely initialize native simulator states.
    rng = np.random.default_rng(709)
    q = np.load(ROOT / "ant_val" / "visual.npy")
    out = []
    with h5py.File(ROOT / "visual_antmaze_medium_stitch_val.h5") as f:
        for j in range(10000):
            i, l = rng.integers(0, len(q), size=2)
            a, b = q[i], q[l]
            if not 6 < np.linalg.norm(a - b) < 14.5:
                continue
            path = route.path(a, b)
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            if not 10 < length < 15:
                continue
            xy = np.stack([f["xy"][i * 5], f["xy"][l * 5]])
            out.append(dict(episode=j, start=0, length=0, xy=xy))
            if len(out) == n:
                return out
    raise RuntimeError("insufficient development goals")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", default="models/gait_0.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tag", default="v1")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--lookahead", type=float, default=1.8)
    p.add_argument("--speed", type=float, default=0.98)
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.75)
    p.add_argument("--steps", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(2)
    if not Path("models/ant_map.npz").exists():
        save_map()
    pol = AntPolicy(
        args.path,
        args.device,
        n=args.samples,
        speed=args.speed,
        lookahead=args.lookahead,
        margin=args.margin,
        strength=args.strength,
        steps=args.steps,
    )
    dev = cases(pol.route, args.n)
    evaluate_h(pol, "ant", batch=args.batch, dev=dev, record=f"results/hdev/ant/{args.tag}.json")


if __name__ == "__main__":
    main()
