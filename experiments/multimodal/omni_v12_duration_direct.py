"""Apply the same Chord controller at two training durations."""

from pathlib import Path

import torch

from . import omni_v12_chord_direct as source
from .omni_v12_cache import file_digest

reference = source.reference
covariance = source.covariance
policy = source.policy
base = source.base
FITS = source.FITS.parent / "duration_fit"
SEED = source.SEED
PREFIX = source.PREFIX
WIDTH = source.WIDTH
LENGTH = source.LENGTH
KINDS = ["direct", "chord", "short", "muted"]


def load():
    initial, hashes = source.load()
    path = FITS / "plan.json"
    spec = source.read(path)
    assert spec["code"] == file_digest(Path("experiments/multimodal/omni_v12_duration_fit.py"))
    assert spec["short"] == file_digest(source.FITS / "plan.json")
    early = source.read(source.FITS / "plan.json")
    for k in ("inputs", "policy", "encoder", "prior", "seed", "sources", "coverage", "visual", "batch"):
        assert spec[k] == early[k]
    assert spec["steps"] == 12000 and spec["modes"] == ["chord"]
    file = FITS / "chord_12000.pt"
    meta = source.read(file.with_suffix(".json"))
    assert meta["sha"] == file_digest(file) and meta["plan"] == file_digest(path)
    val = torch.load(file, map_location="cpu", weights_only=True)
    assert (val["plan"], val["seed"], val["mode"], val["step"]) == (meta["plan"], SEED, "chord", 12000)
    model = policy.Model()
    model.load_state_dict(val["state"])
    model.eval().requires_grad_(False).to(device="cuda", memory_format=torch.channels_last)
    return dict(chord=model, short=initial["chord"]), dict(chord=meta["sha"], short=hashes["chord"])


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        if kind == "short":
            super().__init__(net, ssl, "chord", {"chord": heads["short"]})
        else:
            super().__init__(net, ssl, kind, heads)
