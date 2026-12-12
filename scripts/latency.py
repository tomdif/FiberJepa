"""Batch-one RGB to a CPU-resident 25-action plan, excluding file and simulator I/O."""

import argparse
import contextlib
import hashlib
import io
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import Observations, plan_observed, save_result
from fiber.lewm import LeWMPolicy
from fiber.population import PopulationPolicy
from scripts.native import standard


def metrics(x):
    x = np.asarray(x, dtype=float)
    return dict(
        median_ms=float(np.median(x)),
        p95_ms=float(np.quantile(x, 0.95)),
        mean_ms=float(x.mean()),
        min_ms=float(x.min()),
        max_ms=float(x.max()),
    )


def inputs(task):
    with Archive(task) as ds:
        rows = ds.episodes.public(50, 42, 25)
        rgb = ds.frames(rows)
        goal = ds.frames(rows + 25)
        na = ds.act.shape[1]
    return rows, [
        Observations(a[None], b[None], np.zeros((1, 5, na), np.float32), False)
        for a, b in zip(rgb, goal)
    ]


@torch.inference_mode()
def bench(task, n, warmup, seed, repeats, output):
    rows, pairs = inputs(task)
    torch.manual_seed(42)
    p = standard(task, "cuda", seed)
    if task == "tworoom":
        p.meta.update(parameters=sum(t.numel() for t in p.model.parameters()), device="cpu")
    if task == "pusht":
        p.meta["device"] = "cuda"
    models = {"fiber": p, "lewm": LeWMPolicy(task)}
    if task == "pusht":
        models["bridge"] = PopulationPolicy(
            f"models/push_{seed}.pt",
            device="cuda",
            n=256,
            iters=12,
            schedule=(25,),
            commit=25,
            sweep=True,
            rate=1.0,
            flow=f"models/path_{seed}.pt",
        )
    if task == "cube":
        from fiber.neural import NeuralPolicy

        models["fiber_no_projection"] = NeuralPolicy(
            f"models/neural_cube_{seed}.pt", device="cuda", iters=0
        )

    def one(policy, obs):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        plan = plan_observed(policy, obs, [None], [0])
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t) * 1e-6
        if plan.shape != (1, 25, obs.history.shape[-1]) or not np.isfinite(plan).all():
            raise ValueError(plan.shape)
        return ms, hashlib.sha256(plan.tobytes()).hexdigest()

    result = dict(
        task=task,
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
        warmup=warmup,
        samples=n,
        repeats=repeats,
        models={k: v.meta for k, v in models.items()},
        records=[],
    )
    print("warming", task, flush=True)
    for policy in models.values():
        for obs in pairs[-warmup:]:
            with contextlib.redirect_stdout(io.StringIO()):
                one(policy, obs)
    t = time.monotonic()
    for rep in range(repeats):
        for i in range(n):
            calls = {}
            keys = list(models)
            # Cycle the order so the last model is not systematically advantaged.
            at = (i + rep) % len(keys)
            keys = keys[at:] + keys[:at]
            obs = pairs[i]
            for key in keys:
                with contextlib.redirect_stdout(io.StringIO()):
                    ms, digest = one(models[key], obs)
                calls[key] = dict(ms=ms, actions_sha256=digest)
            result["records"].append(dict(row=int(rows[i]), repetition=rep, calls=calls))
            if i % 10 == 9:
                print(task, i + 1, "elapsed", round(time.monotonic() - t, 2), flush=True)
    summary = {k: metrics([r["calls"][k]["ms"] for r in result["records"]]) for k in models}
    result["summary"] = summary
    for k, v in summary.items():
        print(
            task,
            k,
            models[k].meta["parameters"],
            round(v["median_ms"], 3),
            round(v["p95_ms"], 3),
            "speedup",
            round(summary["lewm"]["median_ms"] / v["median_ms"], 2),
            flush=True,
        )
    save_result(output / (task + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/latency/batch1"))
    x = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    assert 0 < x.n <= 50 and 0 < x.warmup <= 50
    for name in x.tasks:
        bench(name, x.n, x.warmup, x.seed, x.repeats, x.out)
        torch.cuda.empty_cache()
