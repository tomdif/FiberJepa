"""Use an identical controller for baseline, additional replay and interaction arms."""

import argparse
from pathlib import Path

import torch

from . import omni_v12_chord_direct as source
from . import omni_v12_paired_fit as fit
from .omni_v12_cache import file_digest

base = source.base
policy = source.policy
reference = source.reference
covariance = source.covariance
PREFIX = WIDTH = LENGTH = 0
KINDS = ["direct", "chord", "replay", "absolute"]


def configure(seed):
    global SEED, FITS
    assert seed in fit.SEEDS
    SEED = seed
    FITS = fit.OUT / str(seed)


def parse(worker=False):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", choices=list(fit.SEEDS), required=True, type=int)
    if worker:
        p.add_argument("--worker", choices=range(8), required=True, type=int)
    args = p.parse_args()
    configure(args.seed)
    return args


def load():
    ref = fit.read(fit.parent.OUT / "plan.json")
    model, start = fit.initial(SEED, ref)
    p = fit.read(FITS / "plan.json")
    lock = file_digest(FITS / "plan.json")
    assert p["start"] == start["sha"] and p["start_plan"] == start["plan"]
    assert p["parent"] == file_digest(fit.parent.OUT / "plan.json")
    assert p["code"] == file_digest(Path(fit.__file__)) and ref["code"] == file_digest(
        Path(fit.parent.__file__)
    )
    assert p["seed"] == SEED and p["tune"] == fit.SEEDS[SEED] and p["modes"] == KINDS[2:]
    assert p["steps"] == 2000 and p["reuse"] == (SEED == 42)
    assert ref["policy"] == file_digest(Path(policy.__file__)) and ref["direct"] == file_digest(
        Path(source.__file__)
    )
    assert ref["branches"] == file_digest(fit.parent.branch.PLAN)
    convert = lambda m: m.eval().requires_grad_(False).to(device="cuda", memory_format=torch.channels_last)
    models = {"chord": convert(model)}
    hashes = {"chord": start["sha"]}
    rng = None
    for k in p["modes"]:
        reuse = p["reuse"] and k == "absolute"
        path = (fit.parent.OUT if reuse else FITS) / f"{k}_2000.pt"
        d = fit.read(path.with_suffix(".json"))
        assert d["sha"] == file_digest(path) and d["plan"] == (p["parent"] if reuse else lock)
        if rng is not None:
            assert d["states"] == rng
        rng = d["states"]
        spec = torch.load(path, map_location="cpu", weights_only=True)
        assert (
            spec["seed"] == p["tune"]
            and spec["step"] == 2000
            and spec["mode"] == k
            and spec["plan"] == d["plan"]
        )
        net = policy.Model()
        net.load_state_dict(spec["state"])
        models[k] = convert(net)
        hashes[k] = d["sha"]
    return models, hashes


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        if kind == "direct":
            super().__init__(net, ssl, "direct", heads)
        else:
            super().__init__(net, ssl, "chord", {"chord": heads[kind]})
