"""Batch-one timings of the public stream API on fixed public RGB sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .catalog import NAMES, OUT, ROOT, measured, read, require
from .multitask import DEVICES

DEST = OUT / "combined"
N = 50
WARM = 5
INTERVALS = (5, 10)
WEIGHTS = {"earlier": "models/shared/prior_0.pt", "combined": "models/hindsight/hindsight_0.pt"}
TITLES = {"earlier": "Unified", "combined": "Combined"}


def variants(cuda, methods=WEIGHTS):
    return [(k, b) for b in ([False, True] if cuda else [False]) for k in methods]


def models(device, interval):
    from fiber import combined, sparse, unified

    output = {}
    api = unified if interval == 5 else sparse
    for k, b in variants(device == "cuda"):
        if k == "combined":
            actor = combined.controller(WEIGHTS[k], device, interval=interval, accelerate=b)
            stream = combined.Session
        else:
            actor = api.controller(WEIGHTS[k], device, accelerate=b)
            stream = api.Session
        require(
            actor.step == interval
            and actor.meta["parameters"] == 3588993
            and actor.meta["forecasts"] == 641,
            "Fixed controller",
        )
        output[k, b] = (actor, stream)
    return output


def timed(actor, stream, rgb, width, interval, device):
    from .shared import wait

    episode = stream(actor, rgb[-1], width)
    result = []
    for image in rgb[: 5 : interval // 5]:
        wait(device)
        start = time.perf_counter_ns()
        u = episode.advance(image)
        wait(device)
        ns = time.perf_counter_ns() - start
        require(
            isinstance(u, np.ndarray)
            and u.shape == (interval, width)
            and u.dtype == np.float32
            and np.isfinite(u).all()
            and np.abs(u).max() <= 1.000001,
            "Expected a host command block",
        )
        result.append({"ns": ns, "sha256": hashlib.sha256(u.astype("<f4").tobytes()).hexdigest()})
    return result


def filename(task, interval, k, fast):
    return f"{task}_{interval}_{k}" + ("_graph" if fast else "") + ".json"


def measure(device, tasks, dest, intervals, *, build=models):
    import cv2
    import torch

    from .observations import load
    from .shared import backend

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    directory = Path(dest)
    directory.mkdir(parents=True, exist_ok=True)
    for interval in intervals:
        engines = build(device, interval)
        keys = list(engines)
        for task in tasks:
            arr, signature = load(task)
            width = arr["history"].shape[-1]
            records = {key: [] for key in keys}
            for i in range(-WARM, N):
                j = i % len(keys)
                for key in keys[j:] + keys[:j]:
                    sequence = timed(*engines[key], arr["frames"][i % N], width, interval, device)
                    if i >= 0:
                        records[key].append(sequence)
            for k, b in keys:
                actor, _ = engines[k, b]
                times = records[k, b]
                path = directory / filename(task, interval, k, b)
                report = dict(
                    device=backend(device),
                    backend=device,
                    system=platform.system(),
                    python=platform.python_version(),
                    torch=str(torch.__version__),
                    cv2=cv2.__version__,
                    precision=torch.get_float32_matmul_precision(),
                    threads=torch.get_num_threads(),
                    task=task,
                    interval=interval,
                    method=k,
                    accelerate=b,
                    policy=actor.meta,
                    inputs=signature,
                    starts=arr["row"].tolist(),
                    batch=1,
                    warmup=WARM,
                    order=keys,
                    runs=times,
                )
                with path.open("x") as f:
                    json.dump(report, f, allow_nan=False, indent=1)
                    f.write("\n")
                first = [r[0]["ns"] for r in times]
                later = [v["ns"] for r in times for v in r[1:]]
                print(
                    path.name,
                    round(np.median(first) / 1e6, 3),
                    round(np.median(later) / 1e6, 3),
                    flush=True,
                )
        del engines


def audited(hosts=tuple(DEVICES)):
    fits = read(ROOT / "shared/hindsight/fits.json")["weights"]
    yield from audit_stream(hosts, WEIGHTS, TITLES, fits, DEST, "Image stream")


def audit_stream(hosts, weights, titles, fits, directory, suite):
    """Check the same protocol for both pairs of policies."""
    for host in hosts:
        device = DEVICES[host]
        cuda = host != "apple"
        keys = variants(cuda, weights)
        for interval in INTERVALS:
            for task, label in NAMES.items():
                earlier = read(OUT / "shared/apple" / (task + "_unified.json"))
                for k, acc in keys:
                    path = directory / host / filename(task, interval, k, acc)
                    data = read(path)
                    meta = data["policy"]
                    require(
                        data["task"] == task
                        and data["interval"] == interval
                        and data["method"] == k
                        and data["accelerate"] == acc
                        and data["inputs"] == earlier["inputs"]
                        and data["starts"] == earlier["starts"]
                        and len(data["starts"]) == N
                        and data["order"] == [list(x) for x in keys],
                        "Input order",
                    )
                    require(
                        device in data["device"]
                        and data["threads"] == 2
                        and data["backend"] == ("cuda" if cuda else "cpu")
                        and data["warmup"] == WARM
                        and data["precision"] == "highest"
                        and data["batch"] == 1,
                        "Timing conditions",
                    )
                    require(
                        meta["ckpt"] == fits[weights[k]]["ckpt"]
                        and meta["seed"] == 0
                        and meta["parameters"] == 3588993
                        and meta["forecasts"] == 641
                        and meta["calibration_values"] == 1464
                        and meta.get("cuda_graph", False) == acc,
                        "Model identity",
                    )
                    runs = data["runs"]
                    require(
                        len(runs) == N
                        and all(len(q) == (5 if interval == 5 else 3) for q in runs)
                        and all(
                            v["ns"] > 0 and len(bytes.fromhex(v["sha256"])) == 32
                            for q in runs
                            for v in q
                        ),
                        "Missing calls",
                    )
                    model = titles[k] + (" graph" if acc else "")
                    for later in (False, True):
                        block = [[q[0]] if not later else q[1:] for q in runs]
                        ns = np.array([[row["ns"] for row in q] for q in block])
                        stage = "Later" if later else "First"
                        yield measured(
                            suite=suite,
                            task=label,
                            model=model,
                            device=device,
                            parameters=meta["parameters"],
                            unit=f"{stage} {interval}-command block",
                            threads=2,
                            times=ns.ravel() / 1e6,
                            source=path,
                            warmups=WARM * ns.shape[1],
                        )


def section(rows):
    table = [r for r in rows if r["suite"] == "Image stream"]
    output = [
        "## Earlier and combined control on the same image sequences",
        "",
        "The [combined policy](../shared/combined/README.md) uses **3,588,993 parameters** (13.69 MiB at float32) and 1,464 calibration values. It fits a small response map within each episode. Each paired row below uses the same 50 public starts at batch one. Times include RGB processing, search, feedback and returning the requested command block to the host. Graph creation and initial warm-up are excluded.",
        "",
        "The inputs at 0, 5, 10, 15 and 20 commands or at 0, 10 and 20 come from fixed public recordings, independent of what a model asks to do. Each controller remembers its own requests. Later calls measure computation on the recorded stream. Use the [closed-loop results](../shared/combined/README.md) to judge task success. The earlier table of shrinking 25-command plans uses a different return value and history.",
        "",
        "[Timing code](../../experiments/performance/combined.py) · [Reproduction](combined/README.md) · [All calls and parameter counts](calls.csv)",
        "",
    ]
    return timing_table(table, output)


def timing_table(table, output):
    for device in DEVICES.values():
        output.extend(
            [
                f"### {device}",
                "",
                "All times in milliseconds. P95 is the 95th percentile.",
                "",
                "| Steps per image | Task | Controller | First median | First p95 | Later median | Later p95 |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for first in table:
            if first["device"] != device or not first["timed_unit"].startswith("First"):
                continue
            (later,) = [r for r in table if r["source"] == first["source"] and r != first]
            rel = Path(first["source"]).relative_to(OUT)
            n = first["timed_unit"].split()[1].split("-")[0]
            output.append(
                f"| {n} | {first['task']} | [{first['model']}]({rel}) | "
                f"{first['median_ms']:.2f} | {first['p95_ms']:.2f} | "
                f"{later['median_ms']:.2f} | {later['p95_ms']:.2f} |"
            )
        output.append("")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure", "verify"))
    cli.add_argument("--host", choices=tuple(DEVICES), required=True)
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--tasks", nargs="+", choices=tuple(NAMES), default=list(NAMES))
    cli.add_argument("--intervals", nargs="+", type=int, choices=INTERVALS, default=INTERVALS)
    args = cli.parse_args()
    if args.action == "measure":
        measure(
            "cpu" if args.host == "apple" else "cuda",
            args.tasks,
            args.dest or DEST / args.host,
            args.intervals,
        )
    else:
        rows = list(audited([args.host]))
        print(args.host, len(rows), sum(r["calls"] for r in rows))
