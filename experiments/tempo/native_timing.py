"""Measure the fast CPU deployment path with alignment inside the policy."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import cv2
import torch

from experiments.transfer.records import read as load
from experiments.transfer.records import require, sha, write
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.host import trace_cpu

from .host_timing import DEVICE
from .latency import ROOT, describe, sample, summarize
from .timing_inputs import CASES, output, read


def run(dest, *, idle=False, trace=True):
    cv2.setNumThreads(1)
    streams = [read(j) for j in CASES]
    started = time.perf_counter()
    policy = TempoPolicy(1, "cpu")
    torch.set_num_threads(1)
    if trace:
        trace_cpu(policy)
    if idle:
        from fiber.tempo.idle import skip_braked

        skip_braked(policy)
        before = 0
    setup = round((time.perf_counter() - started) * 1000, 4)
    rows = []
    for i in range(-2, 120):
        pair, slot = i % 3, (i // 3) % 40
        rgb, seed = streams[pair]
        row = sample(policy, rgb[:, slot : slot + 1], seed, DEVICE, internal=True)
        if idle:
            row["omitted"] = policy.solver.skipped - before
            before = policy.solver.skipped
        if i >= 0:
            rows.append(dict(pair=CASES[pair], start=slot, **row))
        if i % 20 == 0:
            print(i + 1, summarize(rows)["median_ms"], flush=True)
    write(
        dest,
        dict(
            **({"skip_braked": True, "trace": trace} if idle else {}),
            backend="cpu",
            threads=1,
            policy="tempo",
            device=describe(DEVICE),
            init_ms=setup,
            torch=str(torch.__version__),
            python=platform.python_version(),
            warmups=2,
            streams={str(j): sha(output(j)) for j in CASES},
            episodes=rows,
            summary=summarize(rows),
        ),
    )


def verify(data, ref):
    require(data["streams"] == ref["streams"] and data["threads"] == 1, "Input or thread count")
    records = data["episodes"]
    require(len(records) == 120 and summarize(records) == data["summary"], "Different timings")
    for a, b in zip(records, ref["episodes"], strict=True):
        require(
            all(a[k] == b[k] for k in ("pair", "start", "fallback", "action_digest")),
            "Commands changed",
        )
    print("Verified 3,000 commands", data["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "native.json")
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--skip-braked", action="store_true")
    cli.add_argument("--eager", action="store_true", help="Use with --skip-braked")
    args = cli.parse_args()
    if args.run:
        require(not args.out.exists(), "Use a fresh destination")
        require(not args.eager or args.skip_braked, "Use --eager with --skip-braked")
        run(args.out, idle=args.skip_braked, trace=not args.eager)
    verify(load(args.out), load(ROOT / "cpu_1_tempo.json"))
