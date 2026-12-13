"""Pin the complete controller and per-case comparisons before any holdout rollouts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from fiber import combined, response, secants, sparse, unified

from . import combined_map, loop_bench, search_practice, secant_bench, turn_methods
from .challenge import digest
from .combined_map import FEASIBLE
from .combined_panels import BUDGET, PANELS, SIZES, draw, filenames, specification
from .combined_push import HOME
from .exposure import OLD
from .transcript import DOCS, FITS, ROOT, check, emit, read
from .transfer_lock import lock as prior_lock
from .uncertainty_report import metadata as with_pose

OUT = ROOT / "combined"
LOCK = HOME / "lock.json"
STEPS = (5, 10)
METHODS = ("earlier", "pose", "curves", "trained", "steered", "combined")
TOTAL = 135168
REPS = 100000
RANDOM = 52864771
ALPHA = 0.05
MARGIN = -2.0
NAME = "Fiber-JEPA Unified with response calibration"


@lru_cache
def choices():
    from .change_lock import choices as response_choices

    check(response_choices() == ["pose", "outgoing"], "Altered practice rule")
    check(secant_bench.choice() == "hindsight", "Unexpected training choice")
    folder = DOCS / "secants"
    results = search_practice.report(secant_bench, (folder / "practice.csv").read_text())
    check(
        results == read(folder / "practice.json") and not any(results["repeated"].values()),
        "Search practice check",
    )
    best = results["selected"]
    check(best == combined.SEARCH, "Package disagrees with practice selection")
    return {
        "training": "hindsight",
        "pose": "pose",
        "curves": "half",
        "correction": "outgoing",
        "steered": best if best != "ordinary" else "four",
        "search": best,
        "uncorrected": "trained" if best == "ordinary" else "steered",
    }


def arms(panel, selected):
    check(panel in PANELS, "Panel")
    if panel == "push":
        return METHODS
    if panel == "coupled":
        return ("earlier", selected["uncorrected"], "combined")
    return ("earlier", "combined")


def contrasts(selected):
    for step in STEPS:
        yield step, "push", "combined", "earlier", 25, 0
        yield step, "push", "combined", "earlier", 90, MARGIN
        for first, second in (("curves", "pose"), ("trained", "curves"), ("steered", "trained")):
            yield step, "push", first, second, 25, 0
        for d in (25, 90):
            yield step, "coupled", "combined", selected["uncorrected"], d, 0
        for p in PANELS[2:]:
            yield step, p, "combined", "earlier", BUDGET[p], MARGIN


def grid(selected):
    for p in PANELS:
        for t in STEPS:
            for k in arms(p, selected):
                for s in FITS:
                    yield p, t, k, s


def filename(p, t, k, s):
    return Path(p) / str(t) / str(s) / (k + ".json")


def weights(k, s):
    return loop_bench.path("ordinary" if k in METHODS[:3] else "hindsight", s)


def make(k, s, t, selected):
    fp = weights(k, s)
    check(digest(fp) == loop_bench.metadata()[str(fp)]["ckpt"], "Wrong checkpoint")
    if k == "earlier":
        return (unified if t == 5 else sparse).controller(fp, "cpu")
    if k == "pose":
        from fiber.uncertainty import build

        return build(fp, "cpu", t, "pose")
    if k in ("curves", "trained"):
        return loop_bench.make_agent("ordinary" if k == "curves" else "hindsight", s, t)
    if k == "steered":
        return secant_bench.make_agent(selected["steered"], s, t)
    check(k == "combined", "Unknown variant")
    return combined.controller(fp, "cpu", interval=t)


def metadata(prior, k, s, t, selected):
    if k == "earlier":
        return dict(
            turn_methods.metadata(prior, "unified" if t == 5 else "rolling", s), device="cpu"
        )
    if k == "pose":
        return with_pose(prior, t, "pose", s, "cpu")
    if k in ("curves", "trained"):
        return loop_bench.policy_spec(prior, "ordinary" if k == "curves" else "hindsight", s, t)
    check(k in ("steered", "combined"), "Unknown variant")
    spec = loop_bench.policy_spec(prior, "hindsight", s, t)
    setting = secants.TRIALS[selected["steered" if k == "steered" else "search"]]
    if setting is not None:
        spec[secants.KEY] = asdict(setting)
    if k == "combined":
        spec.update(response=asdict(response.TRIALS["outgoing"]), model=NAME)
    return spec


def sources():
    names = (
        "combined",
        "combined_graph",
        "accelerated",
        "sparse",
        "interval",
        "spans",
        "placement",
        "uncertainty",
        "swept",
        "response",
        "secants",
        "unified",
        "retry",
        "learned_paths",
        "path_prior",
        "mobility",
        "receding",
        "route",
        "evaluate",
        "data",
        "hbench",
    )
    paths = [Path("fiber") / (k + ".py") for k in names]
    paths += sorted(Path("fiber/shared").glob("*.py"))
    studies = (
        "combined_map",
        "combined_panels",
        "combined_push",
        "combined_rooms",
        "combined_archive",
        "combined_lock",
        "combined_run",
        "combined_report",
        "loop_bench",
        "secant_bench",
        "search_practice",
        "change_lock",
        "uncertainty_report",
        "response_report",
        "confirm",
        "exposure",
        "sampling",
        "turn_return",
        "arrangements",
        "turn_methods",
        "transfer",
        "transfer_methods",
        "transfer_lock",
        "strain",
        "families",
        "partition",
        "transcript",
    )
    paths += [Path("experiments/shared") / (k + ".py") for k in studies]
    paths += [
        HOME / "design.md",
        HOME / "protocol.md",
        FEASIBLE,
        loop_bench.MANIFEST,
        OLD / "split_h_cube.json",
        OLD / "stride/panels.json",
        DOCS / "confirmation/draws.csv",
        DOCS / "families.json",
    ]
    for k in ("uncertainty", "curves", "hindsight", "response", "secants"):
        paths += [DOCS / k / f for f in ("design.md", "practice.csv", "practice.json")]
    for p in PANELS:
        paths += filenames(p)
    return {str(p): digest(p) for p in sorted(set(paths))}


def design():
    prior, old = prior_lock()
    chosen = choices()
    matrices = combined_map.verify(draw("push"))
    cases = {p: specification(p) for p in PANELS}
    for p in PANELS:
        check(len(draw(p)) == cases[p]["n"], "Case count")
    policy = {
        str(s): {str(t): {k: metadata(prior, k, s, t, chosen) for k in METHODS} for t in STEPS}
        for s in FITS
    }
    files = {
        str(weights(k, s)): loop_bench.metadata()[str(weights(k, s))]["ckpt"]
        for k in ("earlier", "combined")
        for s in FITS
    }
    targets = [str(filename(*item)) for item in grid(chosen)]
    tests = [list(x) for x in contrasts(chosen)]
    n = sum(SIZES[p] for p, _, _, _ in grid(chosen))
    check(len(set(targets)) == len(targets) == 102 and n == TOTAL, "Attempt count")
    check(len(tests) == 22, "Comparison family")
    return dict(
        previous=old,
        sources=sources(),
        selected=chosen,
        panels=cases,
        matrices=matrices["matrices"],
        policies=policy,
        weights=files,
        expected=targets,
        total=n,
        tests=tests,
        bootstrap=dict(reps=REPS, seed=RANDOM, alpha=ALPHA),
    )


def config(study, key, p, t, k, s):
    check(str(filename(p, t, k, s)) in study["expected"], "Unregistered file")
    return dict(
        panel=p,
        interval=t,
        method=k,
        fit=s,
        lock=key,
        setup=study["panels"][p],
        policy=study["policies"][str(s)][str(t)][k],
    )


def check_models(study):
    import torch

    torch.set_num_threads(2)
    for s in FITS:
        for t in STEPS:
            for k in METHODS:
                one = make(k, s, t, study["selected"])
                check(
                    one.step == t and one.meta == study["policies"][str(s)][str(t)][k],
                    f"Policy mismatch {k}/{s}/{t}",
                )


def register():
    check(not LOCK.exists() and not OUT.exists(), "Registration must precede trials")
    study = design()
    check_models(study)
    emit(LOCK, dict(created=datetime.now(timezone.utc).isoformat(), study=study), True)


def lock(weights=False):
    data = read(LOCK)["study"]
    check(data == design(), "Changed registration")
    if weights:
        check_models(data)
    return data, digest(LOCK)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "verify", "weights"))
    a = cli.parse_args()
    if a.mode == "register":
        register()
    study, key = lock(a.mode == "weights")
    print(key, len(study["expected"]), study["total"], len(study["tests"]), study["selected"])
