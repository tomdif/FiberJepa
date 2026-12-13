"""Verify all updated tensors before evaluating the four matched continuations."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import torch

from fiber import rollout

from . import loop_bench, search_practice, secant_bench
from .challenge import digest
from .rollout_fit import BATCH, HOME, KEY, MODES, RATE, SLOTS, STEPS, file, sources
from .transcript import DOCS, FITS, check, emit, read, sha
from .transfer_lock import lock

EXPERIMENT = "rollout"
TRIALS = {"ordinary": None, **{k: k for k in MODES}}
MANIFEST = HOME / "fits.json"


def source(k, s):
    return loop_bench.path("hindsight", s) if k == "ordinary" else file(k, s)


def read_fit(k, s):
    return torch.load(source(k, s), map_location="cpu", weights_only=True)


def check_fit(k, s, base, m):
    check(k in MODES and s in FITS, "Fit")
    check(set(m) == set(base) | {"rollout_spec"} and m["variant"] == "tracker", "Structure")
    for name, value in base.items():
        if name not in ("model", "step", "steps", "stages"):
            check(loop_bench.identical(m[name], value), f"Changed {name}")
    check(
        m["steps"] == m["step"] + 1 == base["steps"] + STEPS
        and m["stages"] == dict(base["stages"], rollout=STEPS),
        "Steps",
    )
    check(set(m["model"]) == set(base["model"]), "Module names")
    changed = 0
    for name, before in base["model"].items():
        after = m["model"][name]
        check(before.shape == after.shape and before.dtype == after.dtype, "Tensor type")
        if name.startswith(KEY) and not name.endswith(".omega"):
            check(torch.isfinite(after).all(), "Nonfinite parameter")
            changed += int((before != after).sum())
        else:
            check(torch.equal(before, after), f"Changed {name}")
    desc = m["rollout_spec"]
    extra = k.endswith("_extra")
    check(0 < changed <= 102500 and desc["parameters"] == 102500, "Changed parameters")
    check(
        desc["parent"] == digest(source("ordinary", s)) and desc["seed"] == s and desc["mode"] == k,
        "Lineage",
    )
    check(
        desc["device"] == "cuda"
        and desc["graph"]
        and desc["updates"] == STEPS
        and desc["lr"] == RATE
        and desc["batch"] == BATCH,
        "Schedule",
    )
    check(
        desc["slots"] == (SLOTS if extra else 0) and desc["continuous"] == k.startswith("carry"),
        "Treatment",
    )
    check(
        desc["data"]["extra"] == (digest(HOME / "frames.json") if extra else None),
        "Training images",
    )
    check(desc["sources"] == sources(), "Training sources")
    check(
        [x[0] for x in desc["trace"]] == [1, 6, 7, 16, *range(256, STEPS + 1, 256)],
        "Training trace",
    )
    check(
        all(len(row) == 7 and all(0 <= val < 1e7 for val in row) for _, row in desc["trace"]),
        "Finite terms",
    )
    return {x: y for x, y in desc["data"].items() if x != "extra"}, changed


def inspect():
    torch.set_num_threads(2)
    seen = {}
    stored = {}
    for s in FITS:
        orig = source("ordinary", s)
        base = read_fit("ordinary", s)
        check(digest(orig) == loop_bench.metadata()[str(orig)]["ckpt"], "Parent")
        for k in MODES:
            m = read_fit(k, s)
            common, n = check_fit(k, s, base, m)
            check(
                seen.setdefault(s, common) == common,
                "Mismatched demonstration draws, masks or replacement indices",
            )
            stored[str(file(k, s))] = dict(
                ckpt=digest(file(k, s)), changed=n, rollout_spec=m["rollout_spec"]
            )
    check(len({d["ckpt"] for d in stored.values()}) == 12, "Duplicate fit")
    paths = [
        Path("fiber/rollout.py"),
        Path("experiments/shared/rollout_bench.py"),
        HOME / "frames.json",
    ]
    return json.loads(
        json.dumps(dict(weights=stored, code={str(f): digest(f) for f in paths}), allow_nan=False)
    )


@lru_cache
def metadata():
    doc = read(MANIFEST)
    check(all(digest(name) == v for name, v in doc["code"].items()), "Deployment code")
    return doc["weights"]


def make_agent(k, s, step):
    if k == "ordinary":
        return loop_bench.make_agent("hindsight", s, step)
    p = file(k, s)
    check(digest(p) == metadata()[str(p)]["ckpt"], "Checkpoint")
    return rollout.build(p, "cpu", step, calibrate=False)


def policy_spec(prior, k, s, step):
    doc = loop_bench.policy_spec(prior, "hindsight", s, step)
    if k == "ordinary":
        return doc
    meta = metadata()[str(file(k, s))]
    return dict(
        doc,
        model=rollout.NAME,
        updates=doc["updates"] + STEPS,
        ckpt=meta["ckpt"],
        rollout_spec=meta["rollout_spec"],
    )


def baseline():
    text = (DOCS / "secants/practice.csv").read_text()
    doc = read(DOCS / "secants/practice.json")
    check(doc["selected"] == "ordinary" and doc["ledger"] == sha(text.encode()), "Search selection")
    tab, _ = search_practice.decode(secant_bench, text)
    return {key: cell["ordinary"] for key, cell in tab.items()}


def verify(write=False):
    check(
        not write or not search_practice.identity(sys.modules[__name__])[0].exists(),
        "Existing trials",
    )
    doc = inspect()
    emit(MANIFEST, doc, write)
    base, _ = lock()
    for s in FITS:
        for k in TRIALS:
            for step in (5, 10):
                check(
                    make_agent(k, s, step).meta == policy_spec(base, k, s, step),
                    "Source configuration",
                )
    print(len(doc["weights"]), digest(MANIFEST))


if __name__ == "__main__":
    if sys.argv[1:] in (["register"], ["weights"]):
        verify(sys.argv[1] == "register")
    else:
        search_practice.main(sys.modules[__name__])
