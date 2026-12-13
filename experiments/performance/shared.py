"""Time single pairs and subsequent feedback calls on fixed RGB demonstrations.

Use the exact public starts of scripts.latency. All image processing, scoring,
transfer and synchronization are included. The released E5 runtime sets global
determinism options so it runs alone, with the same inputs in a new process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.shared.transcript import TASKS, check
from fiber.shared import planner
from fiber.shared.policy import controller

from .observations import CACHE, N, load

WEIGHTS = Path("models/shared")
DEST = Path("benchmarks/performance/shared")
WARM = 5
DEFAULT = ("paths", "shared")
GRAPHS = {"captured": "shared", "route_graph": "guided", "unified_graph": "unified"}
MODELS = (*DEFAULT, "e5", "guided", "unified", *GRAPHS)


def engine(kind, task, device):
    if kind in GRAPHS:
        from fiber.accelerated import Captured

        return Captured(engine(GRAPHS[kind], task, device))
    if kind == "unified":
        from fiber.unified import controller as unified

        return unified(WEIGHTS / "prior_0.pt", device)
    if kind == "e5":
        from experiments.shared.standard import agent
        from fiber.data import Archive

        with Archive(task) as db:
            return agent(task, kind, 0, device, db)
    if kind == "paths":
        return planner.make(WEIGHTS / "shared_full_0.pt", device, "paths")
    if kind == "guided":
        from fiber.mobility import policy

        return policy(WEIGHTS / "mobility_0.pt", device)
    check(kind == "shared", "Model")
    return controller(WEIGHTS / "tracker_shared_full_0_local.pt", device)


def backend(device):
    if device == "cuda":
        return torch.cuda.get_device_name()
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return platform.processor() or platform.machine()


def wait(device):
    if device == "cuda":
        torch.cuda.synchronize()


def one(actor, device, arr, index):
    prior = [None]
    calls = []
    w = arr["history"].shape[-1]
    for j in range(5):
        obs = SimpleNamespace(
            current=arr["frames"][index : index + 1, j].copy(),
            goal=arr["frames"][index : index + 1, 5].copy(),
            history=arr["history"][index : index + 1, j].copy(),
            replan=j > 0,
        )
        wait(device)
        start = time.perf_counter_ns()
        plan, prior = actor.recurrent(obs, prior)
        wait(device)
        dur = time.perf_counter_ns() - start
        check(
            isinstance(plan, np.ndarray)
            and plan.shape == (1, 25 - 5 * j, w)
            and np.isfinite(plan).all(),
            "Host plan",
        )
        calls.append(dict(ns=dur, sha256=hashlib.sha256(plan.astype("<f4").tobytes()).hexdigest()))
    return calls


@torch.inference_mode()
def run(models, tasks, device, dest, source):
    check(
        len(set(models)) == len(models) and ("e5" not in models or len(models) == 1),
        "Use a separate interpreter for E5",
    )
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    label = backend(device)
    dest.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        arr, digest = load(task, source)
        agents = {m: engine(m, task, device) for m in models}
        for a in agents.values():
            check(a.step == 5, "Expected five commands")
        results = {m: [] for m in models}
        for i in range(-WARM, N):
            order = models[i % len(models) :] + models[: i % len(models)]
            for key in order:
                saved = one(agents[key], device, arr, i % N)
                if i >= 0:
                    results[key].append(saved)
        for name, agent in agents.items():
            v = results[name]
            data = dict(
                task=task,
                method=name,
                device=label,
                backend=device,
                policy=agent.meta,
                inputs=digest,
                starts=arr["row"].tolist(),
                warmup=WARM,
                batch=1,
                order=models,
                precision=torch.get_float32_matmul_precision(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                threads=torch.get_num_threads(),
                opencv=cv2.__version__,
                torch=str(torch.__version__),
                python=platform.python_version(),
                system=platform.system(),
                runs=v,
            )
            path = dest / (task + "_" + name + ".json")
            with path.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
            du = np.array([[c["ns"] for c in r] for r in v]) / 1e6
            print(
                label,
                task,
                name,
                "ms",
                np.median(du, axis=0).round(2),
                "first p95",
                round(np.quantile(du[:, 0], 0.95), 2),
                flush=True,
            )
        del agents


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", choices=MODELS, nargs="+", default=DEFAULT)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--source", type=Path, default=CACHE)
    run(**vars(p.parse_args()))
