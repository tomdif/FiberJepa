"""Time complete eight-action planning calls on real recorded state sequences.

Single-thread CPU. No simulator, rendering, network access or disk IO inside
the timed interval. Verify the returned action matrices against the logged
controller and retain every duration, including slow calls.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import kinetic, reference, trial
from . import kinetic_study as src
from . import protocol as p

OUT = reference.DIR / "planner_latency.json"


def identity():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return platform.processor() or platform.machine()


def stats(ns):
    z = np.asarray(ns, dtype=np.float64) / 1e6
    p.check(z.ndim == 1 and len(z) and np.isfinite(z).all() and z.min() > 0, "Invalid timing")
    return dict(
        calls=len(z),
        median=round(float(np.median(z)), 6),
        p95=round(float(np.quantile(z, 0.95)), 6),
        mean=round(float(np.mean(z)), 6),
        maximum=round(float(z.max()), 6),
    )


def measure(n, system):
    key = "joint", n, 42, 3
    d, meta = src.read(key)
    actor = kinetic.Planner(n, system)
    inputs = trial.split_arrays(d, "inputs", "queries")
    durations = []
    actions = []
    for j in [0, 1, *range(10)]:
        actor.reset()
        goal = d["goal"][j]
        elapsed = []
        returned = []
        for obs in inputs[j]:
            before = time.perf_counter_ns()
            result = actor(obs, goal)
            elapsed.append(time.perf_counter_ns() - before)
            returned.append(result[0])
        durations.append(elapsed)
        actions.extend(returned)
    raw = np.concatenate(durations[2:]).tolist()
    output = np.stack(actions[-len(raw) :])
    error = abs(output - d["chunks"])
    return dict(
        key=list(key),
        input=meta["data"],
        reference=p.key(d["chunks"]),
        actual=p.key(output),
        max_delta=float(error.max()),
        mae=float(error.mean()),
        executed=int(d["length"].sum()),
        episodes=d["queries"].tolist(),
        ms=stats(raw),
        ns=raw,
    )


def verify(d):
    p.check(
        d["source"] == p.digest(__file__)
        and d["weights"] == kinetic.SHA
        and d["lock"] == p.digest(src.LOCK)
        and d["parameters"] == 5244250
        and d["threads"] == 1
        and d["warmup"] == [0, 1]
        and d["device"] == "cpu",
        "Wrong benchmark",
    )
    for n in (8, 16):
        item = d["runs"][str(n)]
        m = item["ms"]
        p.check(
            item["key"] == ["joint", n, 42, 3]
            and m == stats(item["ns"])
            and m["calls"] == sum(item["episodes"])
            and len(item["episodes"]) == 10
            and 0 <= item["mae"] <= item["max_delta"]
            and 0 <= 8 * m["calls"] - item["executed"] < 80,
            "Timing ledger",
        )
        f = src.paths(*item["key"])[0]
        if f.exists():
            p.check(p.digest(f) == item["input"], "Different observations")
            with np.load(f, allow_pickle=False) as x:
                p.check(
                    p.key(x["chunks"]) == item["reference"]
                    and x["queries"].tolist() == item["episodes"]
                    and int(x["length"].sum()) == item["executed"],
                    "Different stream",
                )
        print(n, m, "delta", item["max_delta"], flush=True)


def main(path):
    if path is None:
        verify(json.loads(OUT.read_text()))
        return
    torch.set_num_threads(1)
    system = kinetic.kinematics.load_system(kinetic.SYSTEM, sha256=kinetic.SHA)
    d = dict(
        source=p.digest(__file__),
        weights=kinetic.SHA,
        lock=p.digest(src.LOCK),
        parameters=sum(q.numel() for q in system.parameters()),
        hardware=identity(),
        device="cpu",
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        warmup=[0, 1],
        runs={str(n): measure(n, system) for n in (8, 16)},
    )
    verify(d)
    with path.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--measure", type=Path, help="time on the local CPU and write a new JSON file")
    main(a.parse_args().measure)
