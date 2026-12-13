"""Run RGB controllers on the tucked L-shape stress test."""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, Body, Camera
from experiments.transfer.records import require
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import recovery_rule
from fiber.tempo.sweep import Release, Sweep

from .corner_set import CAPS, END, GROUPS, PILOT, clearance, suite
from .pacing import episode, verify
from .pivot import Pivot

PILOTS = Path("results/tempo-pin")
LONG = dict(slide=True, speed=0.125, prefer=36, target=7.85, pry=0.50, end=7, span=54)
CLEAR = dict(LONG, free=11.5, end=5, span=35, extra=22)
RULES = {
    "long": (0, LONG),
    "clear": (0, CLEAR),
    "watch": (0, dict(CLEAR, span=24, extra=38, patience=9)),
    "hook": (0, dict(CLEAR, pry=-0.07, target=8.0)),
    "direct": (0, dict(CLEAR, direct=True)),
    "soft": (0, dict(CLEAR, pry=0.0, target=7.4)),
    "skip": (0, dict(CLEAR, start_open=12)),
    "pick": (
        0,
        dict(CLEAR, speed=0.15, aim_bias=0.14, fraction=0.205, target=7.65, free=10.9, pry=0.3),
    ),
    "ten": (10, CLEAR),
    "sixteen": (16, CLEAR),
    "sweep": (0, {"slide": True}),
    "lead": (0, {"slide": True, "prefer": 24}),
    "blend": (0, {"slide": True, "pivot": 8.9, "prefer": 17}),
    "drive": (
        0,
        {"slide": True, "speed": 0.125, "prefer": 36, "target": 7.85, "pry": 0.50, "end": 7},
    ),
    "hold": (0, {"slide": True, "speed": 0.085, "prefer": 24, "span": 24, "pry": 0.7, "end": 7}),
    "lead10": (10, {"slide": True, "prefer": 24}),
    "slow": (0, {"slide": True, "speed": 0.056, "span": 50, "slip": 1.0}),
    "quick": (0, {"slide": True, "speed": 0.15, "pry": 0.65, "target": 7.9}),
    "cover": (10, {"slide": True, "speed": 0.085, "target": 8.15, "prefer": 18, "width": 7.6}),
    "pulse": (0, {"slide": True, "speed": 0.16, "rhythm": 2, "span": 44}),
    "renew": (16, None),
    "ratchet": (16, "ratchet"),
    "early": (0, "ratchet"),
    "pivot": (0, {}),
    "wait": (16, {}),
    "slip": (0, {"pry": 0.0, "target": 7.8}),
    "press": (0, {"pry": 0.44, "pressure": 1.0, "target": 8.2}),
}


def trial(base, prefix, option):
    builder = None
    if option == "ratchet":
        builder = recovery_rule
    elif option is not None:
        params = dict(option)
        method = Sweep if params.pop("slide", False) else Pivot
        builder = partial(method, **params)
    return Release(base, builder, prefix=prefix, final=END)


def scores(body, data):
    hold = data["hold"]
    released = clearance(body, data["pose"]) >= 30
    return np.array(
        [((hold > 0) & (hold <= k)).sum() for k in CAPS]
        + [released[:, :k].any(1).sum() for k in (16, 25, 40, 80)]
        + [data["override"].any(1).sum()]
    )


def policy_factory(name, fit):
    return trial(TempoPolicy(COUNT, "cuda", seed=fit, rectify=False), *RULES[name])


@torch.no_grad()
def evaluate(tags, directory, fit, settings, cases, verify_only=False, factory=policy_factory):
    from experiments.transfer.scene import Renderer, Simulator

    tic = time.monotonic()
    torch.set_num_threads(2)
    print("hold", CAPS, "released", (16, 25, 40, 80), "used", flush=True)
    for tag in tags:
        path = directory / f"{tag}_s{fit}"
        if not verify_only:
            path.mkdir(parents=True, exist_ok=True)
        total = 0
        policy = None
        for j, (s, rows) in enumerate(zip(settings, cases, strict=True)):
            f = path / f"trial{j:02d}.npz"
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            if not f.exists():
                require(not verify_only, "Missing trial")
                if policy is None:
                    policy = factory(tag, fit)
                eye = Renderer(body, Camera(**s["camera"]), "cuda")
                result = episode(policy, sim, eye, rows, s["rng"], steps=END)
                with f.with_suffix(".part").open("xb") as out:
                    np.savez_compressed(out, **result)
                f.with_suffix(".part").replace(f)
            with np.load(f, allow_pickle=False) as fp:
                data = dict(fp)
            verify(sim, rows, data)
            total = total + scores(body, data)
        print(tag, total.tolist(), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(RULES))
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=PILOTS)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    evaluate(args.tags, args.directory, args.fit, *suite(PILOT, GROUPS), args.verify_only)
