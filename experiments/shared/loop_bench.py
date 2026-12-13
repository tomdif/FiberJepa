"""Audit six alternative fits and compare all three proposal datasets."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import torch

from fiber import swept
from fiber.uncertainty import build

from . import search_practice
from .challenge import digest
from .transcript import DOCS, FITS, check, emit, read, sha
from .transfer_methods import weights

EXPERIMENT = "hindsight"
ROOT = Path("models") / EXPERIMENT
HOME = DOCS / EXPERIMENT
MANIFEST = HOME / "fits.json"
TRIALS = {"ordinary": None, "rebalanced": "rebalanced", "hindsight": "hindsight"}


def path(k, s):
    check(k in TRIALS and s in FITS, "Unknown fit")
    return weights("unified", s) if k == "ordinary" else ROOT / f"{k}_{s}.pt"


def identical(x, y):
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and torch.equal(x, y)
    if isinstance(x, dict):
        return set(x) == set(y) and all(identical(v, y[k]) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(identical(a, b) for a, b in zip(x, y, strict=True))
    return x == y


def check_fit(k, s, base, net):
    check(set(base) == set(net), "Unexpected top-level data")
    for key in base:
        if key not in ("prior_spec", "path_prior"):
            check(identical(base[key], net[key]), "Other weights changed: " + key)
    a, b = base["path_prior"], net["path_prior"]
    check(set(a) == set(b) and torch.equal(a["scale"], b["scale"]), "Scale")
    for name, v in b.items():
        check(
            v.shape == a[name].shape and v.dtype == a[name].dtype and torch.isfinite(v).all(),
            "Tensor",
        )
    spec = net["prior_spec"]
    parent = base["prior_spec"]
    for key in ("seed", "steps", "bs", "parameters", "parent", "network", "lengths", "config"):
        check(identical(spec[key], parent[key]), "Unmatched architecture or fitting protocol")
    for t, tab in parent["shapes"].items():
        row = spec["shapes"][t]
        for field in ("sha", "windows", "frames"):
            check(identical(row[field], tab[field]), "Archive records")
    check(
        spec["seed"] == s
        and spec["steps"] == 18000
        and spec["bs"] == 1536
        and [v[0] for v in spec["loss"]] == list(range(500, 18001, 500)),
        "Incomplete",
    )
    v = spec["intervention"]
    check(
        spec["training"] == digest("experiments/shared/loop_fit.py")
        and v["baseline"] == digest(path("ordinary", s))
        and v["mode"] == k
        and v["slots"] == 192,
        "Training provenance",
    )
    if k == "hindsight":
        check(
            v["draw"] == digest(HOME / "draw.json")
            and v["images"] == digest(HOME / "outcomes.json"),
            "Simulated example set",
        )
    return v["initial"]


def inspect():
    torch.set_num_threads(2)
    metadata = {}
    for s in FITS:
        source = torch.load(path("ordinary", s), map_location="cpu", weights_only=True)
        initial = set()
        for k in TRIALS:
            file = path(k, s)
            if k == "ordinary":
                net = source
            else:
                net = torch.load(file, map_location="cpu", weights_only=True)
                initial.add(check_fit(k, s, source, net))
            metadata[str(file)] = dict(ckpt=digest(file), prior_spec=net["prior_spec"])
        check(len(initial) == 1, "Different initial weights")
    check(len({v["ckpt"] for v in metadata.values()}) == len(metadata), "Repeated fit")
    sources = {str(p): digest(p) for p in sorted(Path("experiments/shared").glob("loop_*.py"))}
    return json.loads(json.dumps(dict(weights=metadata, sources=sources), allow_nan=False))


@lru_cache
def metadata():
    return read(MANIFEST)["weights"]


def make_agent(k, s, step):
    p = path(k, s)
    check(digest(p) == metadata()[str(p)]["ckpt"], "Weight mismatch")
    return swept.install(build(p, "cpu", step, "pose"), "half")


def policy_spec(prior, k, s, step):
    base = search_practice.expected(swept, prior, "half", s, step)
    return dict(base, **metadata()[str(path(k, s))])


def baseline():
    text = (DOCS / "curves/practice.csv").read_text()
    check(sha(text.encode()) == read(DOCS / "curves/practice.json")["ledger"], "Control ledger")
    tabs, _ = search_practice.decode(swept, text)
    return {key: cell["half"] for key, cell in tabs.items()}


if __name__ == "__main__":
    if sys.argv[1:] in (["register"], ["weights"]):
        result = inspect()
        emit(MANIFEST, result, sys.argv[1] == "register")
        print(len(metadata()), digest(MANIFEST))
    else:
        search_practice.main(sys.modules[__name__])
