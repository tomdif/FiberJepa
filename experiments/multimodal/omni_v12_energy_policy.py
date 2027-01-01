"""Evaluate all summaries of the same learned command distribution."""

from pathlib import Path

import torch

from . import omni_v12_energy_fit as fit
from .omni_v12_cache import file_digest

model = fit.model
source = fit.source.source
policy = source.policy
base = source.base
SEED = fit.SEED
FITS = fit.OUT
KINDS = ["direct", "chord", "distance", "mean", "central", "dense"]
WIDTH = LENGTH = PREFIX = 0


def load():
    fit.source.configure(SEED)
    nets, ids = fit.source.load()
    snap = FITS / "heads.pt"
    plan = FITS / "plan.json"
    p = fit.read(plan)
    meta = fit.read(FITS / "fit.json")
    assert p["teacher"] == ids["chord"] and p["frozen"] == meta["frozen"] == fit.hash_state(nets["chord"])
    assert (
        p["seed"] == SEED
        and p["code"] == file_digest(Path(fit.__file__))
        and p["model"] == file_digest(Path(model.__file__))
    )
    assert file_digest(plan) == meta["plan"] and file_digest(snap) == meta["sha"]
    v = torch.load(snap, map_location="cpu", weights_only=True)
    assert v["plan"] == meta["plan"] and v["seed"] == SEED
    heads = {"chord": nets["chord"]}
    for k in model.MODES:
        head = model.Head()
        head.load_state_dict(v["state"][k], strict=True)
        heads[k] = head.requires_grad_(False).eval().cuda()
    return heads, dict(chord=ids["chord"], heads=meta["sha"])


def predict(heads, before, now, goal, prev, mask, valid):
    f = model.features(heads["chord"], before, now, goal, prev, mask, valid)
    with torch.amp.autocast("cuda", enabled=False):
        u = {k: heads[k](*f) for k in model.MODES}
        return {
            "chord": f[1],
            "distance": u["distance"].mean(1),
            **model.representatives(u["energy"], mask),
        }, u


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        super().__init__(net, ssl, "direct" if kind == "direct" else "chord", heads)
        self.selection = kind
        self.heads = heads

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.selection in ("chord", "direct"):
            return super().plan(x, g, axes)
        initial = self.steps == 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.image(x)
            if initial:
                self.previous = z
                self.g = self.image(g)
                self.last = z.new_zeros(1, 4, 8)
            mask = z.new_zeros(1, 8)
            mask[:, :axes] = 1
            valid = z.new_full((1, 1), float(not initial))
            cmds, u = predict(self.heads, self.previous, z, self.g, self.last, mask, valid)
        self.last = cmds[self.selection].float()
        self.previous = z
        self.events.append(
            dict(
                t=self.steps,
                history=not initial,
                options={k: v[0, :, :axes].tolist() for k, v in cmds.items()},
            )
        )
        self.steps += 4
        return self.last[:, :, :axes].contiguous().cpu().numpy()
