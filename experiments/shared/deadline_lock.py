"""Fix the schedule selected on practice cases, before attempting the reserve."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from fiber.second_chance import build

from . import transfer_lock as original
from .challenge import digest
from .choose_cycle import PILOT, SCORES, compare
from .transcript import FITS, ROOT, check, emit, read
from .transfer import BATCH, GOAL, PUSH, ROOM, SEED, filename
from .transfer_methods import agent, weights
from .windows import FOLDER, SIZES, cases

OUT = ROOT / "deadlines"
LOCK = FOLDER / "lock.json"
SCHEDULES = ("selected", "unified", "short")
LIMIT = {PUSH: 150, ROOM: 210}
TOTAL = 15210
BOOTSTRAP = 186752469
REPS = 100000
TESTS = (
    (PUSH, 75, "unified", 0),
    (PUSH, 90, "unified", -1),
    (ROOM, 210, "unified", -1),
    (PUSH, 90, "short", 0),
    (ROOM, 75, "unified", 0),
)


def grid():
    return [(p, s, k) for p in SIZES for s in FITS for k in SCHEDULES]


def policy(method, seed, choice, device="cuda"):
    if method == "selected":
        return build(weights("unified", seed), device, choice)
    check(method in SCHEDULES, "Unknown policy")
    return agent(method, seed, device)


def core():
    base, sig = original.lock()
    pick = read(SCORES)
    check(pick == compare(PILOT.read_text(), pick["prefix"]), "Selection drift")
    runners = (
        "windows",
        "second_chance",
        "choose_cycle",
        "deadline_lock",
        "deadlines",
        "transfer_report",
        "deadline_report",
    )
    sources = [Path("experiments/shared") / (name + ".py") for name in runners]
    sources += [PILOT, SCORES, FOLDER / "protocol.md", Path("fiber/second_chance.py")]
    panels = {}
    for p in SIZES:
        cases(p)
        f = FOLDER / (p + ".csv")
        panels[p] = dict(
            panel=p,
            task="pusht" if p == PUSH else "fourroom",
            source=digest(f),
            offset=GOAL,
            budget=LIMIT[p],
            seed=SEED[p],
            history=False,
            commit=5,
            batch=BATCH[p],
        )
    check(sum(SIZES[p] for p, _, _ in grid()) == TOTAL, "Trial grid")
    return dict(
        original=sig,
        weights={
            str(weights("unified", s)): base["weights"][str(weights("unified", s))] for s in FITS
        },
        files={str(k): digest(k) for k in sources},
        panels=panels,
        tests=[list(row) for row in TESTS],
        draws=REPS,
        bootstrap=BOOTSTRAP,
        total=TOTAL,
        choice=pick["selected"],
        traces=[str(filename(*entry)) for entry in grid()],
    )


def register():
    check(not OUT.exists() and not LOCK.exists(), "Register before scoring")
    torch.set_num_threads(2)
    data = core()
    data["actors"] = {}
    for seed in FITS:
        models = {}
        for k in SCHEDULES:
            model = policy(k, seed, data["choice"], "cpu")
            check(
                model.meta["ckpt"] == data["weights"][str(weights("unified", seed))]
                and model.step == 5
                and model.meta["forecasts"] == 641,
                "One model and cost",
            )
            models[k] = {**model.meta, "device": "cuda"}
        data["actors"][str(seed)] = models
    emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=data), True)


def lock(verify_weights=False):
    data = read(LOCK)["study"]
    for k, v in core().items():
        check(data[k] == v, "Registration mismatch for " + k)
    if verify_weights:
        check(all(digest(k) == v for k, v in data["weights"].items()), "Weights drift")
    return data, digest(LOCK)


def config(data, key, panel, seed, method):
    return dict(
        **data["panels"][panel], variant=method, policy=data["actors"][str(seed)][method], lock=key
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "verify", "weights"))
    mode = p.parse_args().mode
    if mode == "register":
        register()
    print("Registration", lock(mode == "weights")[1])
