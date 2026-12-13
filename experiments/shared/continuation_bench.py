"""Audit matched proposal learners and compare continuation with fresh planning."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from fiber import duration, swept
from fiber.uncertainty import build

from . import loop_bench, search_practice
from .challenge import digest
from .transcript import DOCS, FITS, check, emit, read, sha
from .transfer_lock import lock

EXPERIMENT = "continuation"
ROOT = Path("models") / EXPERIMENT
HOME = DOCS / EXPERIMENT
MANIFEST = HOME / "fits.json"
MODES = ("start", "masked", "finish")
TRIALS = {"ordinary": None, "duration": ("ordinary", True)}
for mode in MODES:
    TRIALS[mode] = (mode, False)
    TRIALS[mode + "_duration"] = (mode, True)


def settings(k):
    return TRIALS[k] or ("ordinary", False)


def path(k, s):
    method, _ = settings(k)
    check(s in FITS, "Training seed")
    return loop_bench.path("hindsight", s) if method == "ordinary" else ROOT / f"{method}_{s}.pt"


def check_fit(k, s, base, obj):
    check(k in MODES and set(base) == set(obj), "Fit")
    for key in base:
        if key not in ("prior_spec", "path_prior"):
            check(loop_bench.identical(base[key], obj[key]), "Changed parameter outside prior")
    before, after = base["path_prior"], obj["path_prior"]
    check(set(before) == set(after), "Network structure")
    changed = 0
    for name, a in before.items():
        b = after[name]
        check(
            b.dtype == a.dtype and b.shape == a.shape and torch.isfinite(b).all(), "Network values"
        )
        if not torch.equal(a, b):
            check(name not in ("scale", "frequency", "reflect"), "Normalization")
            changed += b.numel()
    spec = obj["prior_spec"]
    ref = base["prior_spec"]
    for key in ("config", "parameters", "lengths", "parent", "seed", "steps", "bs", "network"):
        check(loop_bench.identical(spec[key], ref[key]), "Fit alignment")
    for task in ref["shapes"]:
        for key in ("windows", "sha", "frames"):
            check(spec["shapes"][task][key] == ref["shapes"][task][key], "Training rows")
    check(0 < changed <= spec["parameters"] and spec["seed"] == s, "Updated weights")
    loss = np.asarray(spec["loss"])
    check(
        spec["bs"] == 1536
        and spec["steps"] == 18000
        and loss.shape == (36, 2)
        and np.array_equal(loss[:, 0], np.arange(500, 18001, 500))
        and np.isfinite(loss).all(),
        "Training steps",
    )
    v = spec["intervention"]
    given = ref["intervention"]
    for key in ("slots", "initial", "baseline", "pools", "draw", "images"):
        check(v[key] == given[key], "Earlier fit differs")
    samples = np.random.default_rng(92715263 + s).integers(
        0, 33218, size=(3, 2000, 192), dtype=np.int64
    )
    check(
        v["schedule"] == sha(samples.tobytes())
        and v["sections"] == [10, 15, 20]
        and v["previous"] == (k == "finish")
        and v["mode"] == k,
        "Unmatched segments",
    )
    check(
        v["endpoint_peak"] < 1e-4
        and v["frames"] == digest(DOCS / "rollout/frames.json")
        and v["sampling"] == digest("experiments/shared/loop_fit.py")
        and spec["training"] == digest("experiments/shared/continuation_fit.py"),
        "Training provenance",
    )


def code():
    paths = [
        Path(f)
        for f in (
            __file__,
            "experiments/shared/continuation_fit.py",
            "experiments/shared/loop_fit.py",
            "experiments/shared/rollout_frames.py",
            "experiments/shared/search_practice.py",
            "fiber/duration.py",
            "fiber/path_prior.py",
            "fiber/learned_paths.py",
            "fiber/retry.py",
            "fiber/interval.py",
            HOME / "design.md",
            DOCS / "rollout/frames.json",
            loop_bench.MANIFEST,
        )
    ]
    return {str(p.relative_to(Path.cwd()) if p.is_absolute() else p): digest(p) for p in paths}


def inspect():
    torch.set_num_threads(2)
    weights = {}
    for s in FITS:
        f = path("ordinary", s)
        check(digest(f) == loop_bench.metadata()[str(f)]["ckpt"], "Checkpoint")
        parent = torch.load(f, map_location="cpu", weights_only=True)
        for k in MODES:
            file = path(k, s)
            net = torch.load(file, map_location="cpu", weights_only=True)
            check_fit(k, s, parent, net)
            weights[str(file)] = dict(ckpt=digest(file), prior_spec=net["prior_spec"])
    check(len({v["ckpt"] for v in weights.values()}) == 9, "Repeated checkpoint")
    return json.loads(json.dumps(dict(weights=weights, code=code()), allow_nan=False))


@lru_cache
def metadata():
    result = read(MANIFEST)
    check(result["code"] == code(), "Altered implementation")
    return {**loop_bench.metadata(), **result["weights"]}


def make_agent(k, s, step):
    source = path(k, s)
    check(digest(source) == metadata()[str(source)]["ckpt"], "Unexpected checkpoint")
    model = swept.install(build(source, "cpu", step, "pose"), "half")
    return duration.install(model) if settings(k)[1] else model


def policy_spec(prior, k, s, step):
    original = loop_bench.policy_spec(prior, "hindsight", s, step)
    spec = dict(original, **metadata()[str(path(k, s))])
    if settings(k)[1]:
        spec["duration"] = dict(duration.CONDITION)
    return spec


def baseline():
    text = (DOCS / "hindsight/practice.csv").read_text()
    doc = read(DOCS / "hindsight/practice.json")
    check(
        doc["selected"] == "hindsight" and doc["ledger"] == sha(text.encode()), "Original results"
    )
    tables, _ = search_practice.decode(loop_bench, text)
    return {key: cell["hindsight"] for key, cell in tables.items()}


def verify(write):
    check(
        not write or not search_practice.identity(sys.modules[__name__])[0].exists(),
        "Existing data",
    )
    values = inspect()
    emit(MANIFEST, values, write)
    prior, _ = lock()
    for k in TRIALS:
        for s in FITS:
            for step in (5, 10):
                check(make_agent(k, s, step).meta == policy_spec(prior, k, s, step), "Controller")
    print(len(values["weights"]), digest(MANIFEST))


if __name__ == "__main__":
    if sys.argv[1:] in (["register"], ["weights"]):
        verify(sys.argv[1] == "register")
    else:
        search_practice.main(sys.modules[__name__])
