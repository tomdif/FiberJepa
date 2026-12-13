"""Check the proposal budget and the effect of projection on practice images."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from fiber import combined

from . import outline_methods as policies
from . import v2_fit
from .combined_stream import frames
from .outline_camera import Camera, draw
from .transcript import check, emit, sha
from .transfer import setup

PROOF = v2_fit.HOME / "projection.json"


def check_one(k, file, step, raw, goal):
    who = policies.build(k, file, step)
    corrected = who if k == "raw" else who.policy
    underlying = corrected.policy
    actor = getattr(underlying, "actor", underlying)
    score = actor.score
    calls = []

    def instrument(self, x, g, h, m, view, base, bank):
        gap = (bank.sum(-2) - base.sum(-2)[:, None]).abs().amax(-1)
        calls.append((bank.shape[1] * len(bank), float(gap.max()), int((gap > 1e-4).sum())))
        return score(x, g, h, m, view, base, bank)

    actor.score = MethodType(instrument, actor)
    session = combined.Session(who, goal, 2)
    blocks = []
    # Cover initial search, replanning, prior suffixes, retry and zero padding.
    for j in range(90 // step):
        a = session.advance(np.roll(raw, (j % 3, j % 5), axis=(0, 1)))
        blocks.append(a)
    check([r[0] for r in calls] == [129, 128, 128, 128, 128] * len(blocks), "Forecast count")
    peak = max(r[1] for r in calls)
    count = sum(r[2] for r in calls)
    check(count > 0 if k == "clamp" else count == 0, "Projection control")
    initial = sum(r[2] for r in calls[::5])
    return dict(
        calls=len(blocks),
        forecasts=sum(r[0] for r in calls),
        max_sum_error=peak,
        over=count,
        initial_over=initial,
        actions=sha(np.stack(blocks).astype("<f4").tobytes()),
    )


def exercise(file):
    raw, goal = frames()
    tilt = Camera(draw(0, 0, 9, pilot=True))
    result = {}
    for step in (5, 10):
        for method in ("v2", "raw", *policies.INTERVENTIONS):
            item = check_one(method, file, step, raw, goal)
            result[f"{method}_{step}"] = item
            print(method, step, item["max_sum_error"], item["over"], flush=True)
        check(result[f"v2_{step}"] == result[f"raw_{step}"], "Native passthrough")
        table = [check_one(method, file, step, tilt(raw), tilt(goal)) for method in ("raw", "v2")]
        check(table[0]["actions"] != table[1]["actions"], "Camera control inactive")
        result[f"camera_{step}"] = table
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "record", "verify"))
    mode = parser.parse_args().mode
    setup()
    if mode == "smoke":
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scratch.pt"
            torch.save(v2_fit.compose(0, "both"), path)
            exercise(path)
    else:
        path = v2_fit.path(0)
        record = v2_fit.audit()["weights"][str(path)]
        check(record["ckpt"] == sha(path.read_bytes()), "Fit")
        emit(
            PROOF,
            dict(weights=record["ckpt"], settings=record["spec"], measurements=exercise(path)),
            mode == "record",
        )
