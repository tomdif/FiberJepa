"""Register and check the Unified study separately from the earlier Shared study."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import torch

from .challenge import SIZES, digest, inputs
from .transcript import FITS, ROOT, check, emit, inventory, read
from .transfer import ARMS, BATCH, GOAL, OUT, PUSH, ROOM, SEED, STEPS, N, filename
from .transfer_draw import BASE, FIELDS
from .transfer_methods import METHODS, agent, weights

LOCK = BASE / "lock.json"
TOTAL = 27648
SHORT = 16128
SAMPLES = 100000
RANDOM = 165278504
COMPARISONS = (
    (PUSH, "unified", "shared"),
    (PUSH, "unified", "geometric"),
    (PUSH, "unified", "short"),
    (PUSH, "lean", "lean_geo"),
    (PUSH, "short", "short_geo"),
    (ROOM, "unified", "shared"),
    (ROOM, "unified", "straight"),
    (ROOM, "unified", "unmapped"),
)
LEVEL = 1 - 0.05 / len(COMPARISONS)
MODULES = (
    "unified",
    "path_prior",
    "learned_paths",
    "mobility",
    "retry",
    "route",
    "receding",
    "hbench",
)
RUNNERS = (
    "transfer",
    "transfer_lock",
    "transfer_methods",
    "transfer_draw",
    "transfer_short",
    "distance",
    "breadth",
    "horizon",
    "exploration",
    "mobility",
    "prior_fit",
)


def draws(panel, practice=False):
    key = ("practice-" if practice else "") + panel
    with (BASE / (key + ".csv")).open() as fd:
        data = csv.DictReader(fd)
        check(tuple(data.fieldnames) == FIELDS, "Source file structure")
        table = [{k: int(v) if k in FIELDS[:7] else v for k, v in r.items()} for r in data]
    n = N[panel] // (8 if practice else 1)
    check([r["index"] for r in table] == list(range(n)), "Order")
    check(len({r["episode"] for r in table}) == n, "Separate sources")
    check(len({(r["current"], r["goal"]) for r in table}) == n, "Duplicate pairs")
    check(all(len(r[k]) == 64 for r in table for k in FIELDS[7:]), "Endpoint digests")
    return table


def grid():
    return [(p, s, m) for p in N for s in FITS for m in ARMS[p]]


def core():
    paths = [Path("fiber") / (k + ".py") for k in MODULES]
    paths += [Path("experiments/shared") / (k + ".py") for k in RUNNERS]
    paths += [Path("scripts/get_hjepa.py"), BASE / "protocol.md"]
    panels = {}
    for panel in N:
        table = draws(panel)
        earlier = draws(panel, True)
        for k in ("episode", "family"):
            check(not {r[k] for r in table} & {r[k] for r in earlier}, "Practice overlap")
        check(
            not {r[k] for r in table for k in ("current", "goal")}
            & {r[k] for r in earlier for k in ("current", "goal")},
            "Repeated practice frame",
        )
        file = BASE / (panel + ".csv")
        paths.extend([file, BASE / ("practice-" + panel + ".csv")])
        panels[panel] = dict(
            panel=panel,
            task="pusht" if panel == PUSH else "fourroom",
            source=digest(file),
            offset=GOAL,
            budget=STEPS[panel],
            seed=SEED[panel],
            history=False,
            commit=5,
            batch=BATCH[panel],
        )
    check(
        sum(N[p] for p, _, _ in grid()) == TOTAL and sum(SIZES.values()) * len(FITS) == SHORT,
        "Panel size",
    )
    return dict(
        original=inputs(),
        sources={str(k): digest(k) for k in paths},
        panels=panels,
        traces=[str(filename(*k)) for k in grid()],
        total=TOTAL,
        short=SHORT,
        primary=[list(x) for x in COMPARISONS],
        bootstrap=dict(samples=SAMPLES, seed=RANDOM, level=LEVEL),
    )


def build():
    torch.set_num_threads(2)
    actors, files = {}, {}
    directory = {}
    for k in ("shared-policy", "shared-replication", "shared-proposals"):
        directory.update(inventory(k))
    for s in FITS:
        rows = {}
        for method in METHODS:
            path = weights(method, s)
            d = digest(path)
            check(d == directory[str(path)]["sha256"], "Weights differ from release")
            files[str(path)] = d
            actor = agent(method, s, "cpu")
            check(
                actor.meta["ckpt"] == d and actor.step == 5 and actor.meta["seed"] == s, "Identity"
            )
            forecasts = 225 if method in ("shared", "lean", "lean_geo") else 641
            check(actor.meta["forecasts"] == forecasts, "Candidate count")
            rows[method] = {**actor.meta, "device": "cuda"}
        actors[str(s)] = rows
    return {**core(), "weights": files, "policies": actors}


def lock(verify_weights=False):
    data = read(LOCK)["study"]
    for k, v in core().items():
        check(data[k] == v, "Registration changed for " + k)
    check(
        len(set(data["weights"].values())) == 6 and set(data["policies"]) == set(map(str, FITS)),
        "Incomplete fits",
    )
    if verify_weights:
        check(all(digest(k) == v for k, v in data["weights"].items()), "Fit mismatch")
    return data, digest(LOCK)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "verify", "weights"))
    a = p.parse_args()
    if a.mode == "register":
        check(
            not LOCK.exists() and not OUT.exists() and not (ROOT / "transfer-short").exists(),
            "Register before scoring",
        )
        emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=build()), True)
    print("Registered", TOTAL, "long and", SHORT, "short attempts", lock(a.mode == "weights")[1])
