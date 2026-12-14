"""Paired stream timing for Combined and Unified v2, including image registration."""

from __future__ import annotations

import argparse
from pathlib import Path

from .catalog import NAMES, OUT, ROOT, read, require
from .combined import INTERVALS, audit_stream, filename, measure, timing_table, variants
from .multitask import DEVICES

DEST = OUT / "joint"
WEIGHTS = {"combined": "models/hindsight/hindsight_0.pt", "v2": "models/unified-v2/unified_v2_0.pt"}
TITLES = {"combined": "Combined", "v2": "Unified v2"}
SUITE = "Joint stream"


def fits():
    return {
        **read(ROOT / "shared/hindsight/fits.json")["weights"],
        **read(ROOT / "shared/unified-v2/fits.json")["weights"],
    }


def models(device, interval):
    from fiber import combined, unified_v2

    sources = fits()
    result = {}
    for key, fast in variants(device == "cuda", WEIGHTS):
        api = unified_v2 if key == "v2" else combined
        path = WEIGHTS[key]
        actor = api.controller(path, device, interval=interval, accelerate=fast)
        verify_meta(key, actor.meta, sources[path], fast)
        require(actor.step == interval, "Interval")
        result[key, fast] = (actor, api.Session)
    return result


def verify_meta(key, meta, source, fast):
    require(
        meta["ckpt"] == source["ckpt"]
        and meta["parameters"] == 3588993
        and meta["forecasts"] == 641
        and meta["calibration_values"] == 1464
        and meta["seed"] == 0
        and meta["updates"] == (80096 if key == "v2" else 76000)
        and meta.get("cuda_graph", False) == fast,
        "Timing checkpoint",
    )
    if key == "v2":
        from fiber.registration import REFERENCE

        require(
            meta["registration"] == REFERENCE and meta["v2_spec"] == source["spec"],
            "Missing v2 components",
        )


def audited(hosts=tuple(DEVICES)):
    sources = fits()
    for host in hosts:
        for interval in INTERVALS:
            for task in NAMES:
                for k in WEIGHTS:
                    baseline = None
                    for fast in [False] if host == "apple" else [False, True]:
                        doc = read(DEST / host / filename(task, interval, k, fast))
                        verify_meta(k, doc["policy"], sources[WEIGHTS[k]], fast)
                        sequence = [r["sha256"] for q in doc["runs"] for r in q]
                        require(baseline is None or sequence == baseline, "Changed commands")
                        baseline = sequence
    yield from audit_stream(hosts, WEIGHTS, TITLES, sources, DEST, SUITE)


def section(rows):
    table = [r for r in rows if r["suite"] == SUITE]
    return timing_table(
        table,
        [
            "## Unified v2 and Combined",
            "",
            "A [Unified v2 fit](../shared/unified-v2/README.md) contains **3,588,993 parameters** and 1,464 calibration values. The two policies have the same parameter count and evaluate 641 trajectories per decision. Each comparison includes RGB processing, feedback, search and the return of a command block. Unified v2 checks the goal image for visible edges on the first call.",
            "",
            "The same 50 recordings per task are replayed at both camera rates. The order rotates. These images do not depend on what the policy requests. First and later rows describe compute time, independent of [task success](../shared/outlines/README.md). The two timing campaigns have separate samples for Combined.",
            "",
            "[Protocol and raw calls](joint/README.md) · [Timing code](../../experiments/performance/joint.py) · [Parameter counts and timings](calls.csv)",
            "",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "verify"))
    p.add_argument("--host", choices=tuple(DEVICES), required=True)
    p.add_argument("--dest", type=Path)
    p.add_argument("--tasks", nargs="+", choices=tuple(NAMES), default=list(NAMES))
    p.add_argument("--intervals", nargs="+", type=int, choices=INTERVALS, default=INTERVALS)
    args = p.parse_args()
    if args.action == "measure":
        measure(
            "cpu" if args.host == "apple" else "cuda",
            args.tasks,
            args.dest or DEST / args.host,
            args.intervals,
            build=models,
        )
    else:
        rows = list(audited([args.host]))
        print(args.host, len(rows), sum(r["calls"] for r in rows))
