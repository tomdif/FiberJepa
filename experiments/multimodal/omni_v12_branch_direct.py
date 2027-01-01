"""One RGB controller at inference. No branching or task selectors."""

from pathlib import Path

import torch

from . import omni_v12_chord_direct as source
from .omni_v12_cache import file_digest

reference = source.reference
covariance = source.covariance
policy = source.policy
base = source.base
FITS = Path("results/multimodal/omni_v12/comparison/branch_train")
SEED = 9181
PREFIX = source.PREFIX
WIDTH = source.WIDTH
LENGTH = source.LENGTH
KINDS = ["direct", "chord", "absolute", "relative"]


def load():
    initial, hashes = source.load()
    path = FITS / "plan.json"
    spec = source.read(path)
    assert spec["code"] == file_digest(Path("experiments/multimodal/omni_v12_branch_fit.py"))
    assert spec["original"] == file_digest(source.FITS / "plan.json") and spec["policy"] == file_digest(
        Path(policy.__file__)
    )
    assert spec["direct"] == file_digest(Path(source.__file__)) and spec["parent"] == hashes["chord"]
    assert spec["branches"] == file_digest(FITS.parent / "sibling_data/plan.json")
    assert (spec["modes"], spec["seed"], spec["steps"]) == (["relative", "absolute"], SEED, 2000)
    heads = {"chord": initial["chord"]}
    weights = {"chord": hashes["chord"]}
    rng = None
    for k in KINDS[2:]:
        file = FITS / (k + "_2000.pt")
        meta = source.read(file.with_suffix(".json"))
        assert meta["sha"] == file_digest(file) and meta["plan"] == file_digest(path)
        if rng is None:
            rng = meta["states"]
        else:
            assert meta["states"] == rng
        val = torch.load(file, map_location="cpu", weights_only=True)
        assert (val["plan"], val["seed"], val["mode"], val["step"]) == (meta["plan"], SEED, k, 2000)
        model = policy.Model()
        model.load_state_dict(val["state"])
        heads[k] = model.eval().requires_grad_(False).to(device="cuda", memory_format=torch.channels_last)
        weights[k] = meta["sha"]
    return heads, weights


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        if kind == "direct":
            super().__init__(net, ssl, "direct", heads)
        else:
            super().__init__(net, ssl, "chord", {"chord": heads[kind]})
