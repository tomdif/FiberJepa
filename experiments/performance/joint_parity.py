"""Check GPU command parity through registration, replans and retries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.shared.combined_stream import frames
from experiments.shared.outline_camera import Camera, draw
from experiments.shared.transcript import emit, sha

from .catalog import read, require
from .joint import DEST, WEIGHTS, fits, verify_meta
from .multitask import DEVICES

N = 210


def inputs(tilted):
    x, y = frames()
    camera = Camera(draw(0, 0, 9, pilot=True)) if tilted else lambda z: z
    return x, camera(y), camera


def run(dest):
    import torch

    from experiments.shared.transfer import setup
    from fiber import unified_v2 as api
    from fiber.registration import grid

    setup()
    path = WEIGHTS["v2"]
    ref = fits()[path]
    out = {}
    for step in (5, 10):
        engines = [api.controller(path, "cuda", interval=step, accelerate=b) for b in (False, True)]
        for b, actor in enumerate(engines):
            verify_meta("v2", actor.meta, ref, bool(b))
        for kind in ("native", "tilted"):
            x, goal, camera = inputs(kind == "tilted")
            require((grid(goal) is None) == (kind == "native"), "Practice registration")
            streams = [api.Session(m, goal, 2) for m in engines]
            calls = []
            for i in range(N // step):
                rgb = camera(np.roll(x, (3 * i % 19, 7 * i % 17), axis=(0, 1)))
                a, b = [s.advance(rgb) for s in streams]
                calls.append(
                    dict(
                        image=sha(rgb.tobytes()),
                        eager=sha(a.tobytes()),
                        graph=sha(b.tobytes()),
                        different=int(np.count_nonzero(a != b)),
                        maximum=float(np.max(np.abs(a - b))),
                    )
                )
            graph = engines[1].policy.policy
            phases = sorted(getattr(graph, "actor", graph).graphs)
            out[f"{kind}_{step}"] = dict(goal=sha(goal.tobytes()), calls=calls, phases=phases)
            print(kind, step, len(calls), max(r["maximum"] for r in calls), flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    emit(
        dest,
        dict(policy=ref, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), tests=out),
        True,
    )


def verify(host, dest):
    doc = read(dest)
    require(
        doc["policy"] == fits()[WEIGHTS["v2"]] and DEVICES[host] in doc["gpu"], "Hardware or file"
    )
    baseline = read("benchmarks/shared/combined/acceleration.json")
    require(len(doc["tests"]) == 4, "Expected both rates and both cameras")
    count = 0
    for step in (5, 10):
        (phases,) = [t["phases"] for t in baseline if t["interval"] == step]
        for kind in ("native", "tilted"):
            v = doc["tests"][f"{kind}_{step}"]
            require(len(v["calls"]) == N // step and v["phases"] == phases, "Captured stages")
            require(len(bytes.fromhex(v["goal"])) == 32, "Goal")
            for q in v["calls"]:
                require(
                    len(bytes.fromhex(q["image"])) == len(bytes.fromhex(q["graph"])) == 32
                    and q["different"] == q["maximum"] == 0
                    and q["graph"] == q["eager"],
                    "Different commands",
                )
                count += 1
    for k in ("native", "tilted"):
        a, b = [doc["tests"][f"{k}_{step}"] for step in (5, 10)]
        require(
            a["goal"] == b["goal"]
            and [q["image"] for q in a["calls"][: N // 10]] == [q["image"] for q in b["calls"]],
            "Input consistency",
        )
    require(doc["tests"]["native_5"]["goal"] != doc["tests"]["tilted_5"]["goal"], "Tilted image")
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=("a100", "rtx"))
    p.add_argument("--write", action="store_true")
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    dest = a.dest or DEST / a.host / "parity.json"
    if a.write:
        run(dest)
    print(a.host, verify(a.host, dest), "matched blocks")
