"""Time Unified on the same first images as the H-JEPA reference timers."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.shared.transfer import setup
from experiments.shared.transfer_methods import agent
from experiments.shared.unified_public import LONG, HeldFrame
from fiber.accelerated import Captured
from fiber.hbench import load_panel

from .catalog import OUT, read, require
from .first import WARMUPS, N, sha256


@torch.inference_mode()
def run(task, dest, check_only):
    setup()
    reference = read(OUT / ("first-" + task + ".json"))
    cases = load_panel(task)
    width = 5 if task == "cube" else 2
    inputs = []
    for rec, item in zip(reference["records"], cases, strict=True):
        images = item["pixels"]
        require((rec["episode"], rec["step"]) == (item["episode"], item["start"]), "Source")
        require(
            rec["pixels"] == sha256(images[0]) and rec["goal"] == sha256(images[1]), "Camera input"
        )
        inputs.append(
            SimpleNamespace(
                current=images[:1],
                goal=images[1:],
                history=np.zeros((1, 5, width), np.float32),
                replan=False,
            )
        )
    require(len(inputs) == N, "Start count")
    if check_only:
        print(task, "matched", N, flush=True)
        return
    eager = agent("unified", 0)
    graph = Captured(eager)
    models = dict(
        unified=eager, held_frame=HeldFrame(eager), graph=graph, held_graph=HeldFrame(graph)
    )
    result = dict(
        task=task,
        policy=eager.meta,
        batch=1,
        torch=str(torch.__version__),
        python=platform.python_version(),
        precision=torch.get_float32_matmul_precision(),
        gpu=torch.cuda.get_device_name(),
        threads=torch.get_num_threads(),
        opencv=cv2.getNumThreads(),
        warmup=WARMUPS,
        records=[],
    )
    order = list(models)
    for i in range(-WARMUPS, N):
        obs = inputs[i]
        pivot = i % len(order)
        calls = {}
        for k in order[pivot:] + order[:pivot]:
            a = models[k]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            u, _ = a.recurrent(obs, [None])
            first = u[:, 0].copy()
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) * 1e-6
            require(
                u.shape == (1, (10 if a.step == 10 else 25), width) and np.isfinite(u).all(),
                "Action",
            )
            calls[k] = dict(
                ms=ms, action=sha256(first), block=sha256(u[:, : a.step]), commit=a.step
            )
        require(len({v["action"] for v in calls.values()}) == 1, "First action changed")
        for left, right in (("unified", "graph"), ("held_frame", "held_graph")):
            require(calls[left]["block"] == calls[right]["block"], "Changed commands")
        if i >= 0:
            result["records"].append(
                dict(index=i, pixels=sha256(obs.current), goal=sha256(obs.goal), calls=calls)
            )
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / f"unified-{task}.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        task,
        {
            k: round(float(np.median([v["calls"][k]["ms"] for v in result["records"]])), 2)
            for k in models
        },
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tasks", nargs="+", choices=LONG, default=LONG)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    for name in args.tasks:
        run(name, args.dest, args.check_only)
