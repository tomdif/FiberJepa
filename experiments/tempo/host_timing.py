"""Interleave CPU schedules across identical RGB sequences in a balanced order."""

from __future__ import annotations

import argparse
import itertools
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.transfer.records import read as load
from experiments.transfer.records import require, sha, write
from fiber.tempo.host import trace_cpu

from .latency import ROOT, describe, make, sample, summarize
from .timing_inputs import CASES, output, read

MODES = ("eager_1", "eager_2", "trace_1", "trace_2")
SEED = 94361
DEVICE = torch.device("cpu")


def schedule(n=120):
    rounds = np.array(list(itertools.permutations(MODES)))
    require(n % len(rounds) == 0, "Use all permutations equally")
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.permutation(rounds) for _ in range(n // len(rounds))]).tolist()


def check(result, ref):
    require(
        result["streams"] == ref["streams"] and result["device"] == ref["device"], "Unmatched test"
    )
    require(result["order"] == schedule(), "Unbalanced schedule")
    reference = ref["episodes"]
    require(
        len(reference) == 120 and ref["policy"] == "tempo" and ref["batch"] == 1, "Reference cohort"
    )
    for mode in MODES:
        rows = result["measurements"][mode]
        stats = summarize(rows)
        require(stats == result["summary"][mode] and stats["n"] == 3000, "Wrong latency")
        same = sum(
            a["action_digest"] == b["action_digest"] for a, b in zip(rows, reference, strict=True)
        )
        require(
            all(
                (a["pair"], a["start"], a["fallback"]) == (b["pair"], b["start"], b["fallback"])
                for a, b in zip(rows, reference, strict=True)
            ),
            "Stream order",
        )
        print(mode, same, stats, flush=True)
        require(same == 120, "Different commands")


def run(dest):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ref = load(ROOT / "cpu_1_tempo.json")
    streams = [read(j) for j in CASES]
    plan = schedule()
    policies = {}
    init = {}
    results = {k: [] for k in MODES}
    for mode in MODES:
        t = time.perf_counter()
        model = make("tempo", 1, DEVICE)
        torch.set_num_threads(int(mode[-1]))
        if mode.startswith("trace"):
            model = trace_cpu(model)
        init[mode] = round((time.perf_counter() - t) * 1000, 4)
        policies[mode] = model
        for j in range(2):
            rgb, seed = streams[j]
            sample(model, rgb[:, :1], seed, DEVICE)
    for i, order in enumerate(plan):
        j, slot = i % 3, i // 3
        images, seed = streams[j]
        for mode in order:
            torch.set_num_threads(int(mode[-1]))
            row = sample(policies[mode], images[:, slot : slot + 1], seed, DEVICE)
            results[mode].append(dict(pair=CASES[j], start=slot, **row))
        if i % 6 == 0 or i == 119:
            print(
                i + 1,
                {k: summarize(v)["median_ms"] for k, v in results.items()},
                [
                    k
                    for k in MODES
                    if results[k][-1]["action_digest"] != ref["episodes"][i]["action_digest"]
                ],
                flush=True,
            )
    record = dict(
        streams={str(j): sha(output(j)) for j in CASES},
        device=describe(DEVICE),
        torch=str(torch.__version__),
        python=platform.python_version(),
        warmups=2,
        init_ms=init,
        order=plan,
        measurements=results,
        summary={k: summarize(v) for k, v in results.items()},
    )
    write(dest, record)
    check(record, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "host.json")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        require(not args.out.exists(), "Fresh destination")
        run(args.out)
    else:
        check(load(args.out), load(ROOT / "cpu_1_tempo.json"))
