"""Launch PAARBench in a separate process that sends only RGB images."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.paarbench.frozen import BASE

from .fit import MODES
from .panel import N, batches, filename
from .policy import Policy

OUT = Path("results/branch")
TAGS = ("bank", *MODES)


def respond(child, policy):
    def rgb(raw):
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 224, 224, 3)

    unit = N * 224 * 224 * 3
    while initial := child.stdout.read(2 * unit):
        if len(initial) != 2 * unit:
            raise ValueError("Incomplete RGB pair")
        initial = rgb(initial).reshape(N, 2, 224, 224, 3)
        current = initial[:, 0]
        start = time.monotonic()
        policy.reset(current, initial[:, 1])
        duration = 0
        for j in range(20):
            if j:
                current = rgb(child.stdout.read(unit))
            t = time.monotonic()
            u = policy.block(current)
            duration += time.monotonic() - t
            child.stdin.write(np.asarray(u, dtype="<f4").tobytes())
            child.stdin.flush()
        child.stdin.write(bytes.fromhex(policy.opening))
        child.stdin.flush()
        print(
            "Batch seconds",
            round(time.monotonic() - start, 2),
            "planning",
            round(duration, 2),
            "first offers",
            policy.opening,
            flush=True,
        )


def run(
    kind, tag, fit=0, out=OUT, device="cuda", replay=False, slice_id=0, slices=1, factory=Policy
):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    folder = out / kind / tag
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(BASE.resolve()), str(Path.cwd())]),
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    cmd = [
        ".venv/bin/python",
        "-m",
        "experiments.branch.arena",
        kind,
        "--tag",
        tag,
        "--fit",
        str(fit),
        "--out",
        str(folder.resolve()),
        "--slice-id",
        str(slice_id),
        "--slices",
        str(slices),
    ]
    if replay:
        subprocess.run([*cmd, "--replay"], cwd=BASE, env=env, check=True)
        return
    policy = factory(tag, fit, device)
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as child:
        try:
            respond(child, policy)
            if child.wait():
                raise RuntimeError("Simulator failed")
        except BaseException:
            child.terminate()
            raise
    for i, (name, j, _) in enumerate(batches(kind)):
        if i % slices == slice_id and not (folder / filename(name, j, fit)).is_file():
            raise ValueError("Incomplete run")


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("kind", choices=("pilot", "smoke", "fresh", "public"))
    c.add_argument("tags", nargs="+", choices=TAGS)
    c.add_argument("--fit", type=int, choices=(0, 42, 3072), default=0)
    c.add_argument("--out", type=Path, default=OUT)
    c.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    c.add_argument("--slice-id", type=int, default=0)
    c.add_argument("--slices", type=int, default=1)
    c.add_argument("--replay", action="store_true")
    args = vars(c.parse_args())
    for t in args.pop("tags"):
        run(tag=t, **args)
