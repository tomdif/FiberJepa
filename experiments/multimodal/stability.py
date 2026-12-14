"""Verify optimizer probes, stdout timings and evaluation ranks for complete fits."""

from __future__ import annotations

import argparse
import math

import numpy as np

from . import audit, freeze, tables
from .download import digest
from .robot_data import ensure

FOLDER = audit.PAPER / "training"
GROUPS = ("shared", "ordered", "limits", "scale", "temporal", "paths", "sphere")


def log(text, name, sha, steps, batch, trace=None):
    """Read only the numeric progress lines and the final model name and digest."""
    lines = text.splitlines()
    ensure(lines and lines.pop() == f"{name}.pt {sha}", "Missing checkpoint receipt")
    expected = sorted({1, 16, *range(256, steps + 1, 256), steps})
    previous = peak = 0.0
    for line, step in zip(lines, expected, strict=True):
        entries = line.split()
        ensure(
            entries[::2] == ["step", "loss", "grad", "examples/s", "seconds", "peak_GiB"],
            "Malformed progress record",
        )
        i, loss, grad, rate, elapsed, memory = map(float, entries[1::2])
        ensure(i == step and math.isfinite(loss) and 0 <= grad < math.inf, "Progress out of order")
        ensure(0 < rate < math.inf and previous < elapsed < math.inf, "Invalid elapsed time")
        ensure(0 < memory < math.inf and memory >= peak, "Invalid memory record")
        # Both elapsed seconds and examples/second were rounded when printed.
        ensure(
            abs(rate * elapsed - step * batch) <= 0.05 * elapsed + 0.005 * rate + 0.001,
            "Inconsistent examples per second",
        )
        if trace is not None:
            tail = trace[max(0, step - 256) : step]
            ensure(tail[-1]["step"] == step and len(trace) == steps, "Missing optimizer update")
            ensure(
                abs(tail[-1]["gradient"] - grad) <= 0.000050001
                and abs(float(np.mean([x["loss"] for x in tail])) - loss) <= 0.000005001,
                "Printed loss or gradient does not match training trace",
            )
        previous, peak = elapsed, memory
    return dict(peak_GiB=peak, seconds=previous, examples_per_second=rate)


def row(name, verify):
    record = freeze.lookup(name)
    sha = record["model"]
    settings = record["settings"]
    train = record["trace"]
    update = train["probes"]
    steps = settings["steps"]
    batch = settings["bs"]
    ensure(steps == 26624 and batch == 128, "Unexpected training schedule")
    trace = None
    if verify:
        path = audit.ROOT / "train" / (name + ".json")
        ensure(digest(path) == record["train"], "Changed training log")
        source = audit.record(path)
        ensure(source["checkpoint"] == sha, "Changed final checkpoint")
        trace = source["trace"]
    timings = log((FOLDER / (name + ".txt")).read_text(), name, sha, steps, batch, trace)
    scores = tables.read(name)
    ensure(scores["model"] == sha, "Evaluation used different weights")
    test = scores["results"]["test"]["panel"]
    ranks = {
        "speech_prediction": test["speech"]["predictions"]["rank"]["z_label"],
        "cria_prediction": test["cria"]["predictions"]["rank"]["z_all_state"],
        "cria_target": test["cria"]["predictions"]["rank"]["z_target_state"],
    }
    width = settings["config"]["latent"]
    ensure(all(1 <= x <= width + 1e-6 for x in ranks.values()), "Effective rank outside range")
    return dict(
        name=name,
        device=settings["device"],
        parameters=record["parameters"],
        steps=steps,
        batch=batch,
        limit=update["clip"],
        clipped=train["clipped"],
        norm_median=train["norm_median"],
        norm_p99=train["norm_p99"],
        norm_max=train["norm_max"],
        probes=update["samples"],
        change_median=update["median"],
        change_p99=update["p99"],
        change_max=update["maximum"],
        latent=width,
        **{"rank_" + k: v for k, v in ranks.items()},
        **timings,
    )


def check(group, write=False, verify=False):
    ensure(group in GROUPS, "No complete progress records registered for this group")
    rows = [row(name, verify) for name in freeze.GROUPS[group]]
    tables.setfile(FOLDER / (group + ".csv"), tables.csv_text(rows), write)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="+", choices=GROUPS)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify-traces", action="store_true")
    args = parser.parse_args()
    for name in args.group:
        print(name, len(check(name, args.write, args.verify_traces)), "fits")
