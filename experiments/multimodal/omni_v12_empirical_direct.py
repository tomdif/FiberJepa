"""Apply every trained weight set with the same direct RGB controller."""

from pathlib import Path

import torch

from . import omni_v12_chord_direct as source
from . import omni_v12_empirical_fit as fit
from . import omni_v12_paired_direct as previous
from .omni_v12_cache import file_digest

policy = source.policy
reference = source.reference
base = source.base
covariance = source.covariance
WIDTH = LENGTH = PREFIX = 0
SEED = fit.SEED
FITS = fit.OUT
KINDS = ["direct", "chord", "replay", *fit.MODES]


def load():
    previous.configure(SEED)
    old, values = previous.load()
    heads = {k: old[k] for k in ("chord", "replay")}
    hashes = {k: values[k] for k in heads}
    spec = fit.read(FITS / "plan.json")
    lock = file_digest(FITS / "plan.json")
    assert spec["code"] == file_digest(Path(fit.__file__)) and spec["fit"] == file_digest(
        previous.FITS / "plan.json"
    )
    assert (
        spec["matched"] == file_digest(fit.data.PLAN)
        and spec["start"] == hashes["chord"]
        and spec["modes"] == fit.MODES
    )
    rng = fit.read(previous.FITS / "replay_2000.json")["states"]
    for mode in fit.MODES:
        f = FITS / mode / "absolute_2000.pt"
        d = fit.read(f.with_suffix(".json"))
        assert d["plan"] == lock and d["sha"] == file_digest(f) and d["states"] == rng
        info = torch.load(f, map_location="cpu", weights_only=True)
        assert (info["plan"], info["seed"], info["mode"], info["step"]) == (lock, 9181, "absolute", 2000)
        model = policy.Model()
        model.load_state_dict(info["state"])
        heads[mode] = model.eval().requires_grad_(False).to(device="cuda", memory_format=torch.channels_last)
        hashes[mode] = d["sha"]
    return heads, hashes


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        if kind == "direct":
            super().__init__(net, ssl, "direct", heads)
        else:
            super().__init__(net, ssl, "chord", {"chord": heads[kind]})
