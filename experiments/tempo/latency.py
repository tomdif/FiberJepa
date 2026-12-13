"""Measure host RGB to host command latency with common development inputs.

The policy follows the recorded input stream, so these times have no success
interpretation. CPU and GPU runs include identical RGB alignment and a blocking
copy of the selected action. Disk access, rendering and physics are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.contour.design import weights
from experiments.replication.design import COUNT
from experiments.replication.rectify import Board
from experiments.transfer.planners import Controller
from experiments.transfer.records import require, sha, write
from fiber.contour.controller import ContourPolicy
from fiber.tempo.controller import TempoPolicy

from .timing_inputs import CASES, output, read

ARMS = ("legacy", "contour", "tempo")
BATCHES = (1, COUNT)
ROOT = Path("benchmarks/tempo/latency")


def make(arm, batch, device):
    if arm == "legacy":
        return Controller(batch, device, weights("pro", 0), "fiber")
    if arm == "contour":
        return ContourPolicy(batch, device, weights("contour", 0), rectify=False)
    require(arm == "tempo", "Unknown policy")
    return TempoPolicy(batch, device, rectify=False)


def describe(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return platform.processor() or platform.machine()


def summarize(records):
    x = np.array([row["act_us"] for row in records], dtype=float)
    t = np.array([row["reset_us"] for row in records], dtype=float)
    require(
        x.shape == (len(records), 25) and np.isfinite(x).all() and x.min() > 0, "Invalid commands"
    )
    require(np.isfinite(t).all() and t.min() > 0, "Invalid reset")

    def ms(a):
        return round(float(a) / 1000, 4)

    return dict(
        n=x.size,
        reset_median_ms=ms(np.median(t)),
        median_ms=ms(np.median(x)),
        p95_ms=ms(np.quantile(x, 0.95)),
        p99_ms=ms(np.quantile(x, 0.99)),
        worst_ms=ms(x.max()),
        mean_ms=ms(x.mean()),
        under_100ms=int((x < 100000).sum()),
    )


@torch.no_grad()
def sample(policy, frames, seed, device, *, internal=False):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = time.perf_counter_ns()
    torch.manual_seed(seed)
    goal = frames[0].to(device)
    if internal:
        policy.reset(goal)
        board = policy.board
    else:
        board = Board(goal)
        policy.reset(board(goal))
    sync()
    reset = time.perf_counter_ns() - start
    times, actions = [], []
    for frame in frames[1:]:
        start = time.perf_counter_ns()
        rgb = frame.to(device)
        a = policy.act(rgb if internal else board(rgb)).detach().cpu().numpy().copy()
        sync()
        times.append(round((time.perf_counter_ns() - start) / 1000, 3))
        actions.append(a)
    v = np.stack(actions)
    require(
        v.shape == (25, frames.shape[1], 2) and np.isfinite(v).all() and np.abs(v).max() <= 1,
        "Action",
    )
    return dict(
        reset_us=round(reset / 1000, 3),
        act_us=times,
        action_digest=hashlib.sha256(v.tobytes()).hexdigest(),
        fallback=int((~board.ok).sum()),
    )


def measure(device, batch, arm, episodes, directory):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{device.type}_{batch}_{arm}.json"
    require(not dest.exists(), "Use a fresh output directory")
    streams = [read(j) for j in CASES]
    start = time.perf_counter_ns()
    policy = make(arm, batch, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    init_ms = round((time.perf_counter_ns() - start) / 1e6, 4)
    params = sum(p.numel() for p in (policy if arm == "tempo" else policy.model).parameters())
    rows = []
    for i in range(-2, episodes):
        k = i % len(streams)
        frames, seed = streams[k]
        slot = i // len(streams) % COUNT if batch == 1 else 0
        x = frames[:, slot : slot + batch]
        row = sample(policy, x, seed, device)
        if i >= 0:
            rows.append(dict(pair=CASES[k], start=slot, **row))
        if i % 12 == 0:
            print(arm, batch, i, summarize([row])["median_ms"], flush=True)
    result = dict(
        clock="perf_counter_ns",
        backend=device.type,
        device=describe(device),
        torch=str(torch.__version__),
        system=platform.system(),
        python=platform.python_version(),
        batch=batch,
        threads=torch.get_num_threads(),
        graph=policy.solver.cap is not None,
        streams={str(j): sha(output(j)) for j in CASES},
        parameters=params,
        policy=arm,
        seed=0,
        init_ms=init_ms,
        warmups=2,
        episodes=rows,
        summary=summarize(rows),
    )
    write(dest, result)
    print(dest, params, result["summary"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--batch", type=int, choices=BATCHES, default=1)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    cli.add_argument("--episodes", type=int)
    cli.add_argument("--out", type=Path, default=ROOT)
    args = cli.parse_args()
    total = args.episodes or (120 if args.batch == 1 else 12)
    for name in args.arms:
        measure(torch.device(args.device), args.batch, name, total, args.out)
