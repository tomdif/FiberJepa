"""Time one ten-command observation on the same public RGB pairs as the reference runs."""

from __future__ import annotations

import argparse
import hashlib
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.shared.interval_lock import lock
from experiments.shared.transcript import check, emit, read, sha
from experiments.shared.transfer import setup
from experiments.shared.transfer_methods import weights
from experiments.shared.unified_public import LONG
from fiber import sparse, unified

OUT = Path("benchmarks/performance")
DEST = OUT / "sparse"
N = 50
WARM = 5


def digest(x):
    return sha(np.ascontiguousarray(x).tobytes())


def inputs(task):
    from fiber.hbench import load_panel

    rows = read(OUT / f"first-{task}.json")["records"]
    pairs = load_panel(task)
    check(len(pairs) == len(rows) == N, "Count")
    width = 5 if task == "cube" else 2
    result = []
    for i, (r, c) in enumerate(zip(rows, pairs, strict=True)):
        x, g = c["pixels"]
        check(r["index"] == i and r["episode"] == c["episode"] and r["step"] == c["start"], "Draw")
        check(r["pixels"] == digest(x) and r["goal"] == digest(g), "Images")
        result.append(
            SimpleNamespace(
                current=x[None].copy(),
                goal=g[None].copy(),
                history=np.zeros((1, 5, width), np.float32),
                replan=False,
            )
        )
    return result


def exercise(policy, fast, rows):
    one = two = [None]
    h = rows[0].history
    hashes = hashlib.sha256()
    calls = 55 if policy.step == 10 else 22
    for j in range(calls):
        item = rows[j % len(rows)]
        obs = SimpleNamespace(current=item.current, goal=item.goal, history=h, replan=bool(j))
        a, one = policy.recurrent(obs, one)
        b, two = fast.recurrent(obs, two)
        first, second = one[0], two[0]
        check(
            np.array_equal(a, b) and first[0] == second[0] == (j + 1) * policy.step,
            "Different actions",
        )
        check(all(torch.equal(first[k], second[k]) for k in (1, 2)), "Memory")
        if first[3] is None:
            check(second[3] is None, "Route appeared")
        else:
            check(
                all(np.array_equal(r, t) for r, t in zip(first[3], second[3], strict=True)), "Route"
            )
        hashes.update(a.tobytes())
        h = a[:, policy.step - 5 : policy.step].copy()
    return dict(calls=calls, commands=hashes.hexdigest())


def time_one(policy, obs):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    u, _ = policy.recurrent(obs, [None])
    first = u[:, 0].copy()
    torch.cuda.synchronize()
    ns = time.perf_counter_ns() - start
    check(u.shape == (1, 10, obs.history.shape[-1]) and np.isfinite(u).all(), "Complete plan")
    return dict(ns=ns, action=digest(first), first5=digest(u[:, :5]), full=digest(u))


@torch.inference_mode()
def measure(dest):
    setup()
    registry, key = lock(True)
    check(sparse.METHOD == registry["methods"]["selected"], "Choice")
    path = weights("unified", 0)
    eager = sparse.controller(path, "cuda")
    fast = sparse.controller(path, "cuda", accelerate=True)
    check(eager.meta == registry["policies"]["0"]["selected"], "Weights")
    device = torch.cuda.get_device_name()
    dest.mkdir(parents=True, exist_ok=True)
    problems = {t: inputs(t) for t in LONG}
    for task, rows in problems.items():
        calls = []
        methods = {"eager": eager, "graph": fast}
        for i in range(-WARM, N):
            obs = rows[i]
            order = list(methods)[:: (-1 if i % 2 else 1)]
            values = {k: time_one(methods[k], obs) for k in order}
            check(values["graph"]["full"] == values["eager"]["full"], "Plan changed")
            if i >= 0:
                calls.append(
                    dict(index=i, pixels=digest(obs.current), goal=digest(obs.goal), calls=values)
                )
        report = dict(
            task=task,
            fit=0,
            policy=eager.meta,
            lock=key,
            torch=str(torch.__version__),
            gpu=device,
            python=platform.python_version(),
            threads=torch.get_num_threads(),
            opencv=cv2.getNumThreads(),
            precision=torch.get_float32_matmul_precision(),
            batch=1,
            warmup=WARM,
            records=calls,
        )
        emit(dest / (task + ".json"), report, True)
        print(task, N, flush=True)
    a = unified.controller(path, "cuda")
    b = unified.controller(path, "cuda", accelerate=True)
    results = {}
    for task, rows in problems.items():
        results[task] = dict(ten=exercise(eager, fast, rows), five=exercise(a, b, rows))
        print("Parity", task, flush=True)
    times = {str(k): v for k, v in fast.actor.times.items()}
    emit(dest / "parity.json", dict(results=results, seconds=times, gpu=device), True)


def verify(dest, write):
    data, key = lock()
    check(data["methods"]["selected"] == sparse.METHOD, "Schedule")
    summary = {}
    for t in LONG:
        record = read(dest / (t + ".json"))
        ref = read(OUT / f"unified-{t}.json")
        check(
            all(
                record[k] == ref[k]
                for k in (
                    "task",
                    "batch",
                    "warmup",
                    "gpu",
                    "torch",
                    "precision",
                    "threads",
                    "opencv",
                )
            ),
            "Hardware and settings",
        )
        check(
            record["policy"] == data["policies"]["0"]["selected"]
            and record["fit"] == 0
            and record["lock"] == key,
            "Checkpoint",
        )
        check(len(record["records"]) == N and record["warmup"] == WARM, "Counts")
        for r, q in zip(record["records"], ref["records"], strict=True):
            check(all(r[k] == q[k] for k in ("index", "pixels", "goal")), "Different image pair")
            for c in r["calls"].values():
                check(
                    c["ns"] > 0
                    and c["action"] == q["calls"]["unified"]["action"]
                    and c["first5"] == q["calls"]["unified"]["block"],
                    "First five changed",
                )
                check(c["full"] == r["calls"]["eager"]["full"], "Different graph")
        summary[t] = {
            k: np.quantile(
                np.array([r["calls"][k]["ns"] for r in record["records"]]) / 1e6, [0.5, 0.95]
            )
            .round(5)
            .tolist()
            for k in ("eager", "graph")
        }
        print(t, summary[t])
    checks = read(dest / "parity.json")
    for t in LONG:
        for k, n in (("ten", 55), ("five", 22)):
            v = checks["results"][t][k]
            check(v["calls"] == n and len(v["commands"]) == 64, "Parity check")
    check(len(checks["seconds"]) == 50 and min(checks["seconds"].values()) > 0, "All phases")
    emit(
        dest / "summary.json",
        dict(
            calls=300,
            matched=150,
            paired_recurrent=231,
            ms=summary,
            setup_seconds=sum(checks["seconds"].values()),
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("measure", "verify"))
    p.add_argument("--dest", type=Path, default=DEST)
    args = p.parse_args()
    if args.mode == "measure":
        measure(args.dest)
    verify(args.dest, args.mode == "measure")
