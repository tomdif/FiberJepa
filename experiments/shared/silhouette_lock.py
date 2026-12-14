"""Lock the fresh comparison of shape readers and contact models before evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import torch

from . import silhouette_cases, v2_lock
from . import silhouette_models as methods
from . import silhouette_panels as env
from .challenge import digest
from .combined_lock import filename
from .transcript import FITS, ROOT, check, emit, read
from .transfer import setup
from .v2_lock import REPS, STEPS, policy_id, signature

NAME = "silhouettes"
HOME = silhouette_cases.HOME
LOCK = HOME / "lock.json"
TOTAL = 125952
FAMILY = 56
RANDOM = 784551006


def arms(p):
    check(p in env.PANELS, "Unknown panel")
    return ("v2", "signed") if p in env.TILTED + env.CHECKS else methods.METHODS


def grid():
    for p in env.PANELS:
        for t in STEPS:
            for s in FITS:
                for k in arms(p):
                    yield p, t, k, s


def tests():
    for t in STEPS:
        for label in (
            "standard",
            "short",
            "corner",
            "small",
            "mirror",
            "tilt_standard",
            "tilt_small",
        ):
            for deadline in (25, 90):
                yield [t, label, "signed", "v2", deadline, 0]
        for label in ("small", "mirror"):
            for right, left in zip(methods.METHODS, methods.METHODS[1:]):
                yield [t, label, left, right, 25, 0]
        yield [t, "short", "reader", "v2", 25, 0]
        yield [t, "corner", "signed", "varied", 25, 0]
        for p in env.CHECKS:
            yield [t, p, "signed", "v2", env.BUDGET[p], -2]


def sources():
    paths = v2_lock.sources("outlines")
    paths.update(methods.training.sources())
    paths.update(methods.cache.provenance())
    extra = [
        HOME / "design.md",
        HOME / "protocol.md",
        methods.cache.LOG,
        methods.MANIFEST,
        Path("fiber/silhouette.py"),
    ]
    extra.extend(
        Path("experiments/shared/silhouette_" + s + ".py")
        for s in ("cases", "retain", "models", "lock", "panels", "run", "report")
    )
    for p in env.PANELS:
        extra.extend(env.inputs(p))
    paths.update({str(p): digest(p) for p in extra})
    return dict(sorted(paths.items()))


def plan():
    silhouette_cases.audit()
    for p in env.PANELS:
        env.draw(p)
    expected = [str(filename(*c)) for c in grid()]
    total = sum(env.COUNTS[p] for p, _, _, _ in grid())
    check(len(expected) == len(set(expected)) == 204 and total == TOTAL, "Grid")
    requested = list(tests())
    check(len(requested) == len(set(map(tuple, requested))) == FAMILY, "Comparisons")
    return dict(
        name=NAME,
        expected=expected,
        total=total,
        sources=sources(),
        weights=methods.files(),
        panels={p: env.spec(p) for p in env.PANELS},
        tests=requested,
        replicates=REPS,
        random=RANDOM,
        alpha=0.05,
        primary="signed",
    )


def policies(study):
    setup()
    models = {}
    for _, t, k, s in grid():
        token = policy_id(t, k, s)
        if token in models:
            continue
        who = methods.make(k, s, t, study["weights"])
        models[token] = signature(who.meta)
        check(who.meta["ckpt"] == study["weights"][str(methods.source(k, s))], "Checkpoint")
    return models


def config(study, key, p, t, k, s):
    f = str(filename(p, t, k, s))
    check(f in study["expected"], "Unregistered trial")
    w = str(methods.source(k, s))
    return dict(
        study=NAME,
        lock=key,
        file=f,
        settings=study["panels"][p],
        step=t,
        variant=k,
        seed=s,
        weight=w,
        ckpt=study["weights"][w],
        policy=study["metadata"][policy_id(t, k, s)],
    )


def register():
    check(not LOCK.exists() and not (ROOT / NAME).exists(), "Already registered or evaluated")
    study = plan()
    study["metadata"] = policies(study)
    emit(LOCK, dict(created=datetime.now(timezone.utc).isoformat(), study=study), True)


@lru_cache
def lock(weights=False):
    doc = read(LOCK)["study"]
    check(plan() == {k: v for k, v in doc.items() if k != "metadata"}, "Registration changed")
    expected = {policy_id(t, k, s) for _, t, k, s in grid()}
    check(
        set(doc["metadata"]) == expected
        and all(len(bytes.fromhex(v)) == 32 for v in doc["metadata"].values()),
        "Policy signatures",
    )
    if weights:
        check(policies(doc) == doc["metadata"], "Model construction differs")
    return doc, digest(LOCK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "verify", "weights"))
    a = parser.parse_args()
    torch.set_num_threads(2)
    if a.mode == "register":
        register()
    doc, key = lock(a.mode == "weights")
    print(key, len(doc["expected"]), doc["total"], len(doc["tests"]), doc["primary"])
