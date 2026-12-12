"""Run the released image-only standard PushT system on PAARBench's targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

BASE = Path("research/PAARBench")
OUT = Path("results/paar_frozen")
HERE = Path(__file__).with_name("arena.py")


def model(fit, device):
    import torch

    from fiber.posterior import PosteriorPush

    inventory = json.loads(Path("benchmarks/artifacts/standard-models.json").read_text())["files"]
    for file in [
        "models/border.npz",
        "models/edge_prior.npz",
        *[f"models/{m}_{fit}.pt" for m in ("push", "contact", "path")],
    ]:
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != inventory[file]["sha256"]:
            raise ValueError(f"Unexpected fitted artifact {file}")
    torch.manual_seed(1900)
    return PosteriorPush(
        f"models/push_{fit}.pt",
        f"models/contact_{fit}.pt",
        hidden=None,
        weight=0.0,
        flow=f"models/path_{fit}.pt",
        device=device,
        n=256,
        iters=12,
        rank=64,
        schedule=[25],
        commit=25,
        sweep=True,
        risk=1.0,
        rate=1.0,
        direct=True,
    )


def send(pipe, policy, n):
    """Traffic consists of RGB bytes in and 25 planar float32 commands out."""
    from fiber.evaluate import Observations, plan_observed

    size = n * 224 * 224 * 3
    batches = 0
    while True:
        data = pipe.stdout.read(2 * size)
        if not data:
            break
        first = np.frombuffer(data, np.uint8).reshape(n, 2, 224, 224, 3)
        goal = first[:, 1]
        current = first[:, 0]
        past = np.zeros((n, 5, 2), np.float32)
        memory = [None] * n
        for i in range(4):
            if i:
                current = np.frombuffer(pipe.stdout.read(size), np.uint8).reshape(goal.shape)
            obs = Observations(current.copy(), goal.copy(), past.copy(), i != 0)
            actions = np.asarray(plan_observed(policy, obs, memory, range(n)), dtype="<f4")
            if actions.shape != (n, 25, 2) or not np.isfinite(actions).all():
                raise ValueError("Nonfinite or malformed policy output")
            past = actions[:, -5:]
            pipe.stdin.write(actions.tobytes())
            pipe.stdin.flush()
        batches += 1
    return batches


def evaluate(mode, fit, out, device):
    t = time.perf_counter()
    env = {
        **os.environ,
        "PYTHONPATH": str(BASE.resolve()),
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "SDL_VIDEODRIVER": "dummy",
        "OMP_NUM_THREADS": "2",
    }
    cmd = [".venv/bin/python", str(HERE.resolve()), mode, "--out", str(out.resolve())]
    if mode != "index":
        cmd.extend(["--fit", str(fit)])
    if mode in ("index", "replay"):
        subprocess.run(cmd, cwd=BASE, env=env, check=True)
        return
    policy = model(fit, device)
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as pipe:
        try:
            batches = send(pipe, policy, 4 if mode == "smoke" else 50)
            if pipe.wait() != 0:
                raise RuntimeError("The simulator process failed")
        except BaseException:
            pipe.terminate()
            raise
    print(
        "Training seed",
        fit,
        "new batches",
        batches,
        "seconds",
        round(time.perf_counter() - t, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "index", "run", "replay"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path)
    p.add_argument("--fits", nargs="+", type=int, choices=(0, 42, 3072), default=(0, 42, 3072))
    args = p.parse_args()
    if args.mode == "index":
        evaluate(
            args.mode, None, args.out or Path("benchmarks/paarbench/segments.json"), args.device
        )
    else:
        for fit in [0] if args.mode == "smoke" else args.fits:
            out = args.out or (Path("scratch/paar_smoke") if args.mode == "smoke" else OUT)
            evaluate(args.mode, fit, out, args.device)
