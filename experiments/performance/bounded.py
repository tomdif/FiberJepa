"""Compare paired, identical input and memory calls for an optional approximation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.shared.transcript import TASKS, check
from fiber import bounded, unified

from .observations import N, load
from .shared import WEIGHTS, backend, wait


def run_one(agent, obs, memory, device):
    wait(device)
    start = time.perf_counter_ns()
    result = agent.recurrent(obs, memory)
    wait(device)
    ns = time.perf_counter_ns() - start
    return (*result, ns)


def fingerprint(x):
    return hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()


@torch.inference_mode()
def measure(device, dest):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    file = WEIGHTS / "prior_0.pt"
    a = unified.controller(file, device)
    b = bounded.controller(file, device)
    dest.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        data, digest = load(task)
        rows = []
        for i in range(-5, N):
            mem = [None]
            row = []
            for j in range(5):
                k = i % N
                obs = SimpleNamespace(
                    current=data["frames"][k : k + 1, j].copy(),
                    goal=data["frames"][k : k + 1, 5].copy(),
                    history=data["history"][k : k + 1, j].copy(),
                    replan=j > 0,
                )
                skipped = b.counts["skipped"]
                if (i + j) % 2:
                    x, new, full = run_one(a, obs, mem, device)
                    y, other, approx = run_one(b, obs, mem, device)
                else:
                    y, other, approx = run_one(b, obs, mem, device)
                    x, new, full = run_one(a, obs, mem, device)
                skip = b.counts["skipped"] - skipped
                err = float(abs(x - y).max())
                carry = float((new[0][2] - other[0][2]).abs().max()) if new[0][2].numel() else 0.0
                check(
                    new[0][0] == other[0][0] and torch.equal(new[0][1], other[0][1]), "Memory drift"
                )
                check(
                    max(err, carry) <= b.tolerance + 0.000002 and (skip or not (err or carry)),
                    "Command bound",
                )
                row.append(
                    dict(
                        full_ns=full,
                        approx_ns=approx,
                        error=err,
                        carry=carry,
                        skip=skip,
                        full=fingerprint(x),
                        bounded=fingerprint(y),
                    )
                )
                # Measure the error conditional on an identical state on every call.
                mem = new
            if i >= 0:
                rows.append(row)
        record = dict(
            task=task,
            device=backend(device),
            batch=1,
            warmup=5,
            torch=str(torch.__version__),
            cpu_threads=torch.get_num_threads(),
            python=platform.python_version(),
            opencv=cv2.__version__,
            tolerance=b.tolerance,
            model=b.meta["ckpt"],
            inputs=digest,
            starts=data["row"].tolist(),
            runs=rows,
        )
        with (dest / (task + ".json")).open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
        print(
            task,
            [round(np.median([r[0][k] for r in rows]) / 1e6, 2) for k in ("full_ns", "approx_ns")],
            sum(v["skip"] for r in rows for v in r),
            max(v["error"] for r in rows for v in r),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dest", type=Path, required=True)
    measure(**vars(p.parse_args()))
