"""Time a complete ten-command decision on the upstream public image pairs."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from .catalog import OUT, measured, read, require
from .joint import TITLES, WEIGHTS, fits, models, verify_meta
from .native import TASK_NAMES

DEST = OUT / "joint/public"
TASKS = ("cube", "pusht", "fourroom")
N = 50
WARM = 5
OPTIONS = ("combined", "v2", "combined_graph", "v2_graph")
SUITE = "Joint first plan"


def measure(dest):
    import cv2
    import torch

    from experiments.shared.transcript import emit
    from experiments.shared.transfer import setup

    from .sparse import digest, inputs, time_one

    setup()
    engines = models("cuda", 10)
    choices = {k + ("_graph" if b else ""): a for (k, b), (a, _) in engines.items()}
    require(tuple(choices) == OPTIONS, "Order")
    dest.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for task in TASKS:
            rows = inputs(task)
            records = []
            for i in range(-WARM, N):
                obs = rows[i]
                cut = i % len(choices)
                order = OPTIONS[cut:] + OPTIONS[:cut]
                calls = {key: time_one(choices[key], obs) for key in order}
                for key in WEIGHTS:
                    require(calls[key]["full"] == calls[key + "_graph"]["full"], "Changed plan")
                if i >= 0:
                    records.append(
                        dict(
                            index=i, pixels=digest(obs.current), goal=digest(obs.goal), calls=calls
                        )
                    )
            report = dict(
                task=task,
                policies={key: v.meta for key, v in choices.items()},
                torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),
                python=platform.python_version(),
                threads=torch.get_num_threads(),
                opencv=cv2.getNumThreads(),
                precision=torch.get_float32_matmul_precision(),
                batch=1,
                warmup=WARM,
                records=records,
            )
            path = dest / (task + ".json")
            require(not path.exists(), "Use a clean destination")
            emit(path, report, True)
            print(task, len(records), flush=True)


def audited(dest=DEST):
    sources = fits()
    for task in TASKS:
        original = read(OUT / ("first-" + task + ".json"))
        path = dest / (task + ".json")
        doc = read(path)
        require(
            all(
                doc[k] == original[k]
                for k in (
                    "task",
                    "gpu",
                    "torch",
                    "batch",
                    "warmup",
                    "threads",
                    "opencv",
                    "precision",
                )
            )
            and "A100" in doc["gpu"]
            and doc["batch"] == 1
            and doc["warmup"] == WARM
            and len(doc["records"]) == N
            and set(doc["policies"]) == set(OPTIONS),
            "Public timing conditions",
        )
        for i, (r, old) in enumerate(zip(doc["records"], original["records"], strict=True)):
            cut = i % len(OPTIONS)
            require(
                all(r[k] == old[k] for k in ("index", "pixels", "goal"))
                and i == r["index"]
                and tuple(r["calls"]) == OPTIONS[cut:] + OPTIONS[:cut],
                "Camera pair or order",
            )
            for method, value in r["calls"].items():
                base = r["calls"][method.removesuffix("_graph")]
                require(
                    value["ns"] > 0
                    and all(
                        value[k] == base[k] and len(bytes.fromhex(value[k])) == 32
                        for k in ("action", "first5", "full")
                    ),
                    "Plan changed",
                )
        for key in OPTIONS:
            plain = key.removesuffix("_graph")
            fast = plain != key
            meta = doc["policies"][key]
            verify_meta(plain, meta, sources[WEIGHTS[plain]], fast)
            ns = [r["calls"][key]["ns"] for r in doc["records"]]
            yield measured(
                suite=SUITE,
                task=TASK_NAMES[task],
                device="A100",
                model=TITLES[plain] + (" graph" if fast else "") + ", ten commands",
                parameters=meta["parameters"],
                threads=doc["threads"],
                unit="Fresh 10-command block",
                times=np.array(ns) / 1e6,
                source=path,
                warmups=WARM,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "verify"))
    p.add_argument("--dest", type=Path, default=DEST)
    a = p.parse_args()
    if a.action == "measure":
        measure(a.dest)
    for r in audited(a.dest):
        print(r["task"], r["model"], r["median_ms"], r["p95_ms"])
