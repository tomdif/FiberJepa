"""Evaluate a fresh Orbit controller. Keep restricted inputs in the simulator."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.paarbench.frozen import BASE
from fiber.orbit.planner import Orbit, Search, Staged
from fiber.orbit.reposition import MotionOnly, Predictive, Reposition, Rim

ROOT = Path("results/orbit")


def batch(stream, n, policy):
    size = n * 224 * 224 * 3
    seen = 0
    while True:
        data = stream.stdout.read(2 * size)
        if not data:
            break
        start = np.frombuffer(data, dtype=np.uint8).reshape(n, 2, 224, 224, 3)
        current = start[:, 0]
        policy.reset(current, start[:, 1])
        tic = time.monotonic()
        forward = 0.0
        for step in range(100):
            if step:
                data = stream.stdout.read(size)
                current = np.frombuffer(data, dtype=np.uint8).reshape(n, 224, 224, 3)
            t = time.monotonic()
            cmd = np.asarray(policy.act(current), dtype="<f4")
            forward += time.monotonic() - t
            stream.stdin.write(cmd.tobytes())
            stream.stdin.flush()
        seen += 1
        print(
            "Batch",
            seen,
            "controller",
            round(forward, 2),
            "with observations",
            round(time.monotonic() - tic, 2),
            "attempted other phase",
            int((policy.offset > 0).sum()),
            flush=True,
        )
    return seen


def run(kind, fit, device, out, tag, replay):
    start = time.monotonic()
    directory = out / kind / tag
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
        "experiments.orbit.arena",
        kind,
        "--fit",
        str(fit),
        "--out",
        str(directory.resolve()),
        "--tag",
        tag,
    ]
    if replay:
        subprocess.run([*cmd, "--replay"], cwd=BASE, env=env, check=True)
        return
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as child:
        try:
            if tag == "motion":
                policy = MotionOnly(fit=fit, device=device)
            elif tag in ("rim", "locked"):
                policy = Rim(fit=fit, device=device, explore=tag != "locked")
            elif tag in ("forecast", "once"):
                policy = Predictive(fit=fit, device=device, explore=tag != "once")
            elif tag in ("reposition", "fixed"):
                policy = Reposition(fit=fit, device=device, explore=tag != "fixed")
            else:
                policy = Orbit(
                    fit=fit,
                    device=device,
                    explore=tag != "single",
                    proposals=Search if tag == "standard" else Staged,
                )
            seen = batch(child, 8 if kind == "smoke" else 50, policy)
            if child.wait():
                raise RuntimeError("Simulator")
        except BaseException:
            child.terminate()
            raise
    print(seen, "new batches", round(time.monotonic() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("smoke", "dev", "test"))
    cli.add_argument(
        "--tag",
        choices=(
            "standard",
            "single",
            "staged",
            "reposition",
            "fixed",
            "forecast",
            "once",
            "rim",
            "locked",
            "motion",
        ),
        default="standard",
    )
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--replay", action="store_true")
    run(**vars(cli.parse_args()))
