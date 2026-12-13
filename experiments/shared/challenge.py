"""Lock the prespecified model, image and analysis inputs before scoring.

A lock can be issued only for the complete set of verified fits. It is never
refreshed by the runner, and it contains no information from evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .controls import ALL, GLOBAL, INTERNAL, LOCAL, SETTINGS, WEIGHTS, complete, make, model_file
from .sampling import DIR, DRAWS, SIZES, SOURCE, draws
from .transcript import DOCS, FITS, ROOT, TASKS, check, emit, read, sha

LOCK = DIR / "lock.json"
OUT = ROOT / "confirmation"
BATCH = 16
TOTAL = 164352
STEPS = 50
COMMANDS = 5
PRIMARY = (
    ("reserve", "paths"),
    ("later", "paths"),
    ("generated", "e5"),
    ("generated", "no_motion"),
    ("generated", "smooth"),
    ("generated", "clip"),
    ("later", "no_codes"),
    ("extreme", "no_late"),
)
BOOTSTRAP = 98557031
DRAWS_COUNT = 100000
CONFIDENCE = 1 - 0.05 / len(PRIMARY)
STAGES = {
    "full": 32000,
    "plain": 32000,
    "actions": 32000,
    "roles": 6000,
    "local": 20000,
    "velocity": 20000,
}
SCRIPTS = (
    "sampling",
    "challenge",
    "controls",
    "confirm",
    "confirm_report",
    "arrangements",
    "families",
    "strain",
    "offprefix",
    "transcript",
    "practice",
    "feedback",
    "peer",
    "published",
    "develop",
    "data",
    "partition",
    "plain",
    "fit",
    "loss",
    "parts_cache",
    "roles",
    "local_fit",
    "combine",
    "settings",
    "extra",
    "public",
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    source = [Path("experiments/shared") / (k + ".py") for k in SCRIPTS]
    source += sorted(Path("fiber/shared").glob("*.py"))
    source += [Path("fiber") / (k + ".py") for k in ("evaluate", "data", "neural")]
    source += [
        Path("scripts/small_rgb.py"),
        DRAWS,
        DIR / "protocol.md",
        DOCS / "arrangements/new.jsonl",
        DOCS / "peer.json",
        DOCS / "families.json",
        DOCS / "palette.json",
    ]
    return {str(p): digest(p) for p in source}


def arms(panel):
    return ALL if panel == "generated" else INTERNAL


def grid():
    for panel in SOURCE:
        for seed in FITS:
            for rule in arms(panel):
                yield panel, seed, rule


def filename(panel, seed, rule):
    return Path(panel) / str(seed) / (rule + ".json")


def raw_config(lock, signature, panel, seed, rule):
    return dict(
        task=SOURCE[panel],
        n=SIZES[panel],
        panel=panel,
        seed=seed,
        variant=rule,
        budget=STEPS,
        offset=25,
        history=False,
        batch=BATCH,
        smoke=False,
        lock=signature,
        policy=lock["agents"][str(seed)][rule],
    )


def stage_file(stage, seed):
    prefix = "shared_" if stage in ("full", "actions", "plain") else ""
    return WEIGHTS / f"{prefix}{stage}_{seed}.pt"


def training(seed, origins):
    """Verify full training pools, schedules, source hashes and assembly."""
    import torch

    items = {}
    hashes = {}
    for stage, n in STAGES.items():
        f = stage_file(stage, seed)
        w = complete(f, stage, seed)
        check(w["steps"] == n, "Training length")
        check(all(digest(k) == v for k, v in w["sources"].items()), "Training source mismatch")
        if stage in ("full", "actions", "plain"):
            check(w["bs"] == 128 and w["graph"] and w["precision"] == "bfloat16", "Global fit")
            check(
                set(w["data"]) == set(TASKS) and origins.setdefault("data", w["data"]) == w["data"],
                "Training pools",
            )
        elif stage == "roles":
            check(
                origins.setdefault("features", w["signatures"]) == w["signatures"], "Feature cache"
            )
        else:
            check(
                w["horizon"] == 5
                and w["bs"] == 320
                and w["graph"]
                and w["attention"] == hashes[str(stage_file("roles", seed))],
                "Local fit",
            )
        hashes[str(f)] = digest(f)
        items[stage] = w
    for rule in ("shared", "no_local_code", "no_global_code", "no_codes"):
        path = model_file(rule, seed)
        v = complete(path, "tracker", seed)
        check(
            v["steps"] == 58000 and all(digest(k) == h for k, h in v["files"].items()), "Assembly"
        )
        stages = {
            "backbone": "actions" if rule in GLOBAL else "full",
            "lens.roles": "roles",
            "lens.local": "velocity" if rule in LOCAL else "local",
        }
        check(
            v["source"]
            == {
                stage_file(t, seed).name: hashes[str(stage_file(t, seed))] for t in stages.values()
            },
            "Unexpected components",
        )
        for prefix, part in stages.items():
            for k, value in items[part]["model"].items():
                check(torch.equal(value, v["model"][f"{prefix}.{k}"]), "Export mismatch")
        hashes[str(path)] = digest(path)
    return hashes


def expected_peer(seed):
    spec = read(DOCS / "peer.json")["policies"]["pusht"][str(seed)]
    head = {**spec, "horizons": [5, 4, 3, 2, 1] * 2, "commit": 5}
    head.pop("probe")
    return head


def agent_specs(seed):
    methods = {}
    for rule in INTERNAL:
        a = make(rule, seed, "cpu")
        check(a.step == COMMANDS and a.meta["seed"] == seed, "One feedback schedule")
        if rule in SETTINGS:
            check(a.meta["forecasts"] == 225 and a.meta["parameters"] == 3008653, "Matched search")
        methods[rule] = {**a.meta, "device": "cuda"}
    methods["e5"] = expected_peer(seed)
    return methods


def core():
    return dict(
        inputs=inputs(),
        sizes=SIZES,
        primary=[list(k) for k in PRIMARY],
        resampling=dict(seed=BOOTSTRAP, n=DRAWS_COUNT, confidence=CONFIDENCE),
        batch=BATCH,
        commands=COMMANDS,
        budget=STEPS,
        expected_rollouts=TOTAL,
        traces=[str(filename(*key)) for key in grid()],
    )


def build():
    import torch

    torch.set_num_threads(2)
    draws()
    origins, weights, agents = {}, {}, {}
    for s in FITS:
        weights.update(training(s, origins))
        agents[str(s)] = agent_specs(s)
    check(len(weights) == len(set(weights.values())) == 30, "Distinct fits")
    for arm in SETTINGS:
        check(
            all(agents[str(s)][arm]["rule"] == agents["0"][arm]["rule"] for s in FITS),
            "Changed configuration",
        )
    check(sum(SIZES[k] for k, _, _ in grid()) == TOTAL, "Unexpected grid")
    return {
        **core(),
        "weights": weights,
        "agents": agents,
        "training": sha(json.dumps(origins, sort_keys=True).encode()),
    }


def lock(weights=False):
    data = read(LOCK)["study"]
    for k, v in core().items():
        check(data[k] == v, "Registration mismatch for " + k)
    if weights:
        check(all(digest(k) == v for k, v in data["weights"].items()), "Changed weights")
    check(
        len(data["weights"]) == 30 and set(data["agents"]) == set(map(str, FITS)), "Missing models"
    )
    return data, digest(LOCK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "weights", "verify"))
    a = parser.parse_args()
    if a.mode == "register":
        check(not LOCK.exists() and not OUT.exists(), "Register before scoring, only once")
        emit(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), study=build()), True)
    data, pin = lock()
    if a.mode == "weights":
        check(build() == data, "Conditions changed")
    print(pin, len(data["traces"]), "files,", TOTAL, "scheduled trials")
