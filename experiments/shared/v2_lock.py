"""Register disjoint, fixed comparisons for the joint Fiber-JEPA controller."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import torch

from . import (
    combined_lock,
    loop_bench,
    outline_cases,
    outline_methods,
    reversal_cases,
    reversal_methods,
    rollout_bench,
    v2_fit,
)
from . import v2_panels as env
from .challenge import digest
from .combined_lock import filename
from .transcript import DOCS, FITS, ROOT, check, emit, read, sha
from .transfer import setup

STUDIES = ("outlines", "reversal")
PANELS = {"outlines": env.OUTLINES, "reversal": env.ACTUATION}
STEPS = (5, 10)
RANDOM = {"outlines": 183042848, "reversal": 711846207}
TOTAL = {"outlines": 159744, "reversal": 104448}
FAMILY = {"outlines": 36, "reversal": 12}
REPS = 100000


def arms(p):
    if p in env.ACTUATION:
        return reversal_methods.METHODS if p == "shift" else reversal_methods.METHODS[:-1]
    if p in env.CHECKS:
        return ("previous", "v2")
    if p in env.TILTED:
        return ("previous", "aligned", "raw", "v2")
    check(p in env.NATIVE, "Panel")
    return ("previous", "contact", "v2", *outline_methods.INTERVENTIONS)


def module(name):
    check(name in STUDIES, "Study")
    return outline_methods if name == "outlines" else reversal_methods


def grid(name):
    for p in PANELS[name]:
        for t in STEPS:
            for s in FITS:
                for k in arms(p):
                    yield p, t, k, s


def tests(name, estimator):
    if name == "outlines":
        for t in STEPS:
            for label in ("standard", "novel"):
                yield [t, label, "contact", "previous", 25, 0]
                for by in (25, 90):
                    yield [t, label, "v2", "previous", by, 0]
            for k in outline_methods.INTERVENTIONS:
                yield [t, "standard", "v2", k, 25, 0]
            for label in ("tilt_standard", "tilt_novel"):
                for k in ("raw", "aligned"):
                    yield [t, label, "v2", k, 25, 0]
            for p in env.CHECKS:
                yield [t, p, "v2", "previous", env.BUDGET[p], -2]
    elif name == "reversal":
        deployed = "ordinary" if estimator == "ordinary" else "adaptive"
        for t in STEPS:
            for p in env.ACTUATION:
                yield [t, p, "adaptive", "ordinary", 90, -2 if p == "nominal" else 0]
            yield [t, "shift", deployed, "previous", 90, 0]
            yield [t, "common", "paired", "ordinary", 90, 0]
    else:
        raise ValueError("Unknown comparison")


def sources(name):
    paths = combined_lock.sources()
    extra = [
        Path("experiments/shared") / (f + ".py")
        for f in (
            "outline_cases",
            "outline_camera",
            "outline_retain",
            "outline_methods",
            "controls",
            "reversal_cases",
            "reversal_methods",
            "actuation",
            "v2_panels",
            "v2_lock",
            "v2_run",
            "v2_report",
            "combined_report",
            "transfer_report",
        )
    ]
    extra.extend(
        (
            DOCS / name / "protocol.md",
            DOCS / name / "design.md",
            v2_fit.MANIFEST,
            loop_bench.MANIFEST,
            rollout_bench.MANIFEST,
            DOCS / "outlines" / "design.md",
        )
    )
    for p in PANELS[name]:
        extra.extend(env.inputs(p))
    if name == "reversal":
        for p in env.NATIVE:
            extra.extend(env.inputs(p))
    paths.update({str(p): digest(p) for p in sorted(set(extra))})
    paths.update(v2_fit.code())
    paths.update(v2_fit.selection()[1])
    return dict(sorted(paths.items()))


def manifest(name):
    weights = {f: r["ckpt"] for f, r in v2_fit.audit()["weights"].items()}
    for s in FITS:
        f = str(outline_methods.source("previous", s))
        weights[f] = loop_bench.metadata()[f]["ckpt"]
        if name == "outlines":
            f = str(outline_methods.source("contact", s))
            weights[f] = rollout_bench.metadata()[f]["ckpt"]
    return weights


def plan(name):
    if name == "reversal":
        reversal_cases.verify()
    else:
        outline_cases.audit()
    for p in PANELS[name]:
        env.draw(p)
    expected = [str(filename(*cell)) for cell in grid(name)]
    total = sum(env.COUNTS[p] for p, _, _, _ in grid(name))
    check(len(expected) == len(set(expected)) and total == TOTAL[name], "Grid")
    estimator = v2_fit.selection()[0]
    requested = list(tests(name, estimator))
    check(len(requested) == FAMILY[name], "Number of primary tests")
    return dict(
        name=name,
        expected=expected,
        total=total,
        sources=sources(name),
        weights=manifest(name),
        panels={p: env.spec(p) for p in PANELS[name]},
        estimator=estimator,
        tests=requested,
        replicates=REPS,
        random=RANDOM[name],
        alpha=0.05,
    )


def policy_id(t, k, s):
    return f"{t}/{s}/{k}"


def signature(metadata):
    return sha(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def policies(study):
    setup()
    name = study["name"]
    models = {}
    methods = module(name)
    for _, t, k, s in grid(name):
        token = policy_id(t, k, s)
        if token in models:
            continue
        who = methods.make(k, s, t, study["weights"])
        models[token] = signature(who.meta)
        check(who.meta["ckpt"] == study["weights"][str(methods.source(k, s))], "Checkpoint")
    return models


def config(study, key, p, t, k, s):
    name = study["name"]
    f = str(filename(p, t, k, s))
    check(f in study["expected"], "Unregistered trial")
    w = str(module(name).source(k, s))
    return dict(
        study=name,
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


def location(name):
    return DOCS / name / "lock.json"


def register(name):
    check(
        not location(name).exists() and not (ROOT / name).exists(),
        "Already registered or evaluated",
    )
    study = plan(name)
    study["metadata"] = policies(study)
    stamp = datetime.now(timezone.utc).isoformat()
    emit(location(name), dict(created=stamp, study=study), True)


@lru_cache
def lock(name, weights=False):
    doc = read(location(name))["study"]
    check(plan(name) == {k: v for k, v in doc.items() if k != "metadata"}, "Registration changed")
    expected = {policy_id(t, k, s) for _, t, k, s in grid(name)}
    check(
        set(doc["metadata"]) == expected
        and all(len(bytes.fromhex(v)) == 32 for v in doc["metadata"].values()),
        "Policy signatures",
    )
    if weights:
        check(policies(doc) == doc["metadata"], "Model construction differs")
    return doc, digest(location(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=STUDIES)
    parser.add_argument("mode", choices=("register", "verify", "weights"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "register":
        register(args.name)
    doc, key = lock(args.name, args.mode == "weights")
    print(key, len(doc["expected"]), doc["total"], len(doc["tests"]), doc["estimator"])
