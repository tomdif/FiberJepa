"""Bind a single map of decoder states to the new visual and word partitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import radial

from . import compass
from . import invariant_fit as earlier
from . import mswc_followup as source
from . import radial_world as world
from .download import digest
from .robot_data import ensure

LOCK = earlier.LOCK.with_name("radial.json")
ROOT = world.ROOT
SHARPNESS = 32.0
SEED = 1924733


def fit(name, sharpness=SHARPNESS):
    prev = earlier.hf
    with np.load(prev.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as params:
        rule = radial.RadialHeading.fit(
            torch.from_numpy(params["states"]),
            torch.from_numpy(prev.anchors()),
            4,
            sharpness=sharpness,
            penalty=prev.PENALTY,
        )
        np.testing.assert_allclose(rule.weight.numpy(), params["weight"][:, :2], atol=1e-9, rtol=0)
        np.testing.assert_allclose(rule.bias.numpy(), params["bias"][:2], atol=1e-9, rtol=0)
    return rule


def scenes(n):
    return np.random.default_rng(SEED).permutation(np.arange(n) % world.COUNT)


def verify(write=False):
    earlier.verify()
    world.read()
    new = json.loads(source.INDEX.read_text())
    ensure(
        new["code"] == digest(source.__file__)
        and new["words"] == list(source.WORDS)
        and new["dev"]["source"] == digest(source.src.pin("dev"))
        and new["dev"]["shared_features"] == 0
        and new["dev"]["zero"] == 0,
        "Invalid external speech record",
    )
    part = new["dev"]
    ensure(
        part["counts"][:8] == [756, 561, 871, 0, 278, 276, 375, 370]
        and sum(part["previous_counts"][:4]) == 417,
        "Unexpected external speech population",
    )
    models = {}
    for name in compass.NAMES:
        h = fit(name)
        models[name] = dict(
            checkpoint=digest(Path("models/multimodal") / (name + ".pt")),
            axes=digest(earlier.hf.ROOT / "axes" / (name + ".npz")),
            radius2=round(h.radius2, 7),
            variance=round(h.variance, 7),
        )
    record = dict(
        code=digest(__file__),
        rule=digest(radial.__file__),
        simulator=digest(world.__file__),
        test=digest(Path(__file__).with_name("radial_eval.py")),
        prior=digest(earlier.LOCK),
        source=digest(source.INDEX),
        sim=digest(world.FILE.with_suffix(".json")),
        parameters=models,
        sharpness=SHARPNESS,
        seed=SEED,
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Already sealed")
        LOCK.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    ensure(record == json.loads(LOCK.read_text()), "Unexpected evaluation setup")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    verify(p.parse_args().write)
