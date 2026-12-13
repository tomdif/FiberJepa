"""Check every command and state against eager across changing goals and clocks."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.shared.transcript import TASKS, check
from fiber.accelerated import Captured

from .observations import N, load
from .shared import engine


@torch.inference_mode()
def verify(name, dest, short):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    eager = engine(name, "tworoom", "cuda")
    graph = Captured(eager)
    cases = {}
    inputs = {}
    for task in TASKS:
        a, inputs[task] = load(task)
        stream = hashlib.sha256()
        calls = 0
        for i in range(2 if short else N):
            plain = fast = [None]
            for j in range(5 if i else 20):
                # Include later clocks and change the input every time.
                k = (i + j // 5) % N
                obs = SimpleNamespace(
                    current=a["frames"][k : k + 1, j % 5],
                    goal=a["frames"][k : k + 1, 5],
                    history=a["history"][k : k + 1, j % 5],
                    replan=j > 0,
                )
                x, plain = eager.recurrent(obs, plain)
                y, fast = graph.recurrent(obs, fast)
                check(x.tobytes() == y.tobytes(), f"Action mismatch {name}, {task}, {i}, {j}")
                check(
                    plain[0][0] == fast[0][0]
                    and all(torch.equal(plain[0][v], fast[0][v]) for v in (1, 2)),
                    f"Carry mismatch {name}, {task}, {i}, {j}",
                )
                if graph.guided:
                    for l, r in zip(plain[0][3] or (), fast[0][3] or (), strict=True):
                        check(np.array_equal(l, r), "Route mismatch")
                stream.update(x.tobytes())
                calls += 1
        cases[task] = dict(calls=calls, digest=stream.hexdigest())
        print(task, name, calls, "exact", flush=True)
    report = dict(
        method=name,
        device=torch.cuda.get_device_name(),
        inputs=inputs,
        cases=cases,
        peak_bytes=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        capture_seconds=graph.times,
    )
    print(
        "captures",
        len(graph.graphs),
        "setup",
        round(sum(graph.times.values()), 2),
        "peak",
        report["peak_bytes"],
        flush=True,
    )
    if not short:
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / ("parity_" + name + ".json")).open("x") as fd:
            json.dump(report, fd, indent=2)
            fd.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["shared", "guided", "unified"])
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--short", action="store_true")
    verify(**vars(p.parse_args()))
