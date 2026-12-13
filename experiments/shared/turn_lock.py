"""Register the 1,024 independent motion tests and the balanced reference subset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from scripts.get_hweights import INFO

from . import interval_lock, placement_report, spans_report
from .challenge import digest
from .ticks import CLOCKS, calls
from .transcript import FITS, ROOT, check, emit, read
from .transfer import PUSH, SEED
from .transfer_draw import BASE
from .transfer_lock import draws
from .transfer_lock import lock as prior
from .turn_methods import E5, METHODS, make, metadata
from .turn_reference import OUT as REFERENCE
from .turn_reference import PEERS, SEEDS, SOURCE, selected
from .turn_return import BATCH, BUDGET, FOLDER, GOAL, file, read_cases
from .windows import FOLDER as OTHER

LOCK = FOLDER / "lock.json"
OUT = ROOT / "turn-return"
N = 1024
TOTAL = 46080
EXTERNAL = 1536
REPS = 100000
RANDOM = 173014215
TESTS = (
    ("wide", "unified"),
    ("late", "rolling"),
    ("both", "late"),
    ("late", "retained"),
    ("unified", "shared"),
    ("unified", "geometric"),
    ("unified", "short"),
    ("unified", "e5"),
    ("late", "e5_ten"),
    ("late", "unified"),
)
CROSS = (("late_final", "hjepa_l2"), ("late_final", "lewm"))
ADJUST = 1 - 0.05 / (len(TESTS) + len(CROSS))
CONFIG = {
    "hjepa_l2": "f4c293e842d9a6601e8b434b627e8a8a08d233209090b5c4a6eef40249bbe6de",
    "lewm": "51cb9a450e9ceceda047b67bd52f5aeae028ee5d4edcdf5de1aa99bffa131dd7",
}


def filename(k, s):
    return Path(str(s)) / (k + ".json")


def peers():
    out = {}
    for k in PEERS:
        for s in SEEDS:
            name = "pusht_" + k
            prefix = f"pusht/{name}/seed{s}/"
            out[f"{k}_{s}.json"] = dict(
                model=k,
                seed=s,
                revision=INFO["revision"],
                code=SOURCE,
                config=CONFIG[k],
                checkpoint=INFO["files"][prefix + name + "_object.ckpt"],
                normalizer=INFO["files"][prefix + "normalizer.pt"],
            )
    return out


def design():
    import csv

    _, origin = interval_lock.lock()
    base, _ = prior()
    rows, key = read_cases("independent")
    check(len(rows) == N and len({r["seed"] for r in rows}) == N, "Independent cases")
    earlier = draws(PUSH) + draws(PUSH, True)
    with (OTHER / "distance.csv").open() as f:
        earlier += list(csv.DictReader(f))
    used = {c[k] for c in earlier for k in ("current", "goal")}
    check(used.isdisjoint(v for r in rows for v in r["frames"]), "Repeated endpoint")
    check(read(CLOCKS)["pusht"]["decisions_after"] == calls(BUDGET), "Peer timing")
    for source, count in [("native", N), ("upstream", len(selected(False)))]:
        d = read(FOLDER / (source + ".json"))["checks"]["independent"]
        check(d["digest"] == key and d["count"] == count, "Unverified goals")
        check(d["indices"] == (list(range(N)) if source == "native" else selected(False)), "Order")
    paths = [
        file("practice"),
        file("independent"),
        CLOCKS,
        OTHER / "distance.csv",
        BASE / "practice-distance.csv",
        Path("fiber/spans.py"),
        Path("fiber/placement.py"),
        Path("scripts/reference_h.py"),
        Path("scripts/get_hweights.py"),
        Path("scripts/hjepa_weights.json"),
        Path("scripts/setup_hjepa.sh"),
    ]
    paths += [
        FOLDER / k
        for k in (
            "design.md",
            "intervals.md",
            "protocol.md",
            "placement.csv",
            "placement.json",
            "spans.csv",
            "spans.json",
            "native.json",
            "upstream.json",
        )
    ]
    paths += [
        Path("experiments/shared") / (k + ".py")
        for k in (
            "placement",
            "spans",
            "placement_report",
            "spans_report",
            "ticks",
            "turn_return",
            "turn_witness",
            "turn_reference",
            "turn_methods",
            "turn_lock",
            "turn_test",
            "turn_report",
        )
    ]
    trials = [str(filename(k, s)) for k in METHODS for s in FITS]
    reference = peers()
    check(len(trials) * N == TOTAL and len(selected(False)) * len(reference) == EXTERNAL, "Totals")
    return dict(
        origin=origin,
        files={str(p): digest(p) for p in paths},
        weights=base["weights"],
        panel="independent",
        source=key,
        offset=GOAL,
        budget=BUDGET,
        history=False,
        batch=BATCH,
        seed=SEED[PUSH],
        n=N,
        selected=["wide", "late"],
        trials=trials,
        total=TOTAL,
        policies={str(s): {k: metadata(base, k, s) for k in METHODS} for s in FITS},
        reference=reference,
        external=EXTERNAL,
        subset=selected(False),
        tests=[list(x) for x in TESTS],
        cross=[list(x) for x in CROSS],
        bootstrap=dict(seed=RANDOM, replicates=REPS, level=ADJUST),
    )


def config(data, key, k, s):
    cfg = {
        t: data[t] for t in ("panel", "source", "offset", "budget", "history", "batch", "seed", "n")
    }
    return dict(**cfg, lock=key, variant=k, fit=s, policy=data["policies"][str(s)][k])


def register():
    import torch

    from fiber.spans import OPTIONS

    check(not LOCK.exists() and not OUT.exists() and not REFERENCE.exists(), "Register first")
    data = design()
    for ref, screen in zip(data["selected"], (placement_report, spans_report), strict=True):
        z = read(screen.SUMMARY)
        text = screen.LEDGER.read_text()
        rebuilt = (
            placement_report.compare(text)
            if screen is placement_report
            else placement_report.compare(text, OPTIONS, "rolling")
        )
        check(z == rebuilt and z["selected"] == ref, "Practice choice")
    torch.set_num_threads(2)
    for s in FITS:
        for k in METHODS:
            if k not in E5:
                a = make(k, s, "cpu")
                spec = data["policies"][str(s)][k]
                check(
                    {**a.meta, "device": "cuda"} == spec and a.step == spec["commit"],
                    "Unmatched actor",
                )
    emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=data), True)


def lock(weights=False):
    data = read(LOCK)["study"]
    check(data == design(), "Changed study")
    if weights:
        check(all(digest(p) == h for p, h in data["weights"].items()), "Changed weights")
    return data, digest(LOCK)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "verify", "weights"))
    mode = cli.parse_args().mode
    if mode == "register":
        register()
    print(lock(mode == "weights")[1], TOTAL, EXTERNAL)
