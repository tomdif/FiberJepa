"""Time the current standard PushT planner side by side with the flat model.

Run from the standard environment. This uses the same 50 image pairs as the
original timings. Both policy objects are deployed intact, including networks
loaded but bypassed by a particular call.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.evaluate import plan_observed
from fiber.lewm import LeWMPolicy
from fiber.posterior import PosteriorPush
from scripts.latency import inputs, metrics

from .catalog import OUT, require


def native(seed=0):
    # Keep these settings identical to scripts/native.py, agent == "covered".
    return PosteriorPush(
        f"models/push_{seed}.pt",
        f"models/contact_{seed}.pt",
        flow=f"models/path_{seed}.pt",
        hidden=None,
        weight=0.0,
        n=256,
        iters=12,
        schedule=[25],
        commit=25,
        sweep=True,
        risk=1.0,
        rate=1.0,
        direct=True,
        device="cuda",
        rank=64,
    )


def call(policy, obs):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    plan = plan_observed(policy, obs, [None], [0])
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) * 1e-6
    require(plan.shape == (1, 25, 2) and np.isfinite(plan).all(), "Output plan")
    return dict(ms=ms, actions_sha256=hashlib.sha256(plan.tobytes()).hexdigest())


@torch.inference_mode()
def run(n, dest):
    require(0 < n <= 50 and (n == 50 or dest != OUT), "Invalid panel")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    rows, obs = inputs("pusht")
    models = {"covered": native(), "lewm": LeWMPolicy("pusht")}
    result = dict(
        task="pusht",
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        precision=torch.get_float32_matmul_precision(),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        batch=1,
        offset=25,
        horizon=25,
        initial_history=False,
        warmup=5,
        samples=n,
        repeats=1,
        models={key: {**p.meta, "device": "cuda"} for key, p in models.items()},
        records=[],
    )
    order = list(models)
    for k in range(-5, n):
        sequence = order[::-1] if k % 2 else order
        with contextlib.redirect_stdout(io.StringIO()):
            calls = {name: call(models[name], obs[k]) for name in sequence}
        if k >= 0:
            result["records"].append(dict(row=int(rows[k]), repetition=0, calls=calls))
            print("Timed", k + 1, flush=True)
    result["summary"] = {
        name: metrics([r["calls"][name]["ms"] for r in result["records"]]) for name in order
    }
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "covered.json").open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--n", type=int, default=50)
    run(**vars(cli.parse_args()))
