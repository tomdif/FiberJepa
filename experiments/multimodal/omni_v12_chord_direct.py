"""Use one shared controller directly from RGB. Replan after four controls."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_net as policy
from . import omni_v12_coherence as covariance
from . import omni_v12_innovation_direct as reference
from . import omni_v12_recourse as base
from .omni_v12_cache import file_digest

KINDS = ["direct", "chord", "plain", "innovation", "muted"]
WIDTH = 0
LENGTH = 0
PREFIX = 0
SEED = 42
FITS = Path("scratch/v12_joint_response/results/multimodal/omni_v12/comparison/chord_fit")


def read(path):
    return json.loads(path.read_text())


def load():
    path = FITS / "plan.json"
    p = read(path)
    assert p["code"] == file_digest(Path("experiments/multimodal/omni_v12_chord_fit.py"))
    assert p["policy"] == file_digest(Path(policy.__file__)) and p["encoder"] == file_digest(
        Path(policy.core.__file__)
    )
    assert p["covariance"] == file_digest(Path(covariance.__file__)) and p["modes"] == policy.MODES
    assert p["seed"] == SEED and p["steps"] == 3000
    assert (
        p["visual"] == file_digest(Path(policy.visual.__file__))
        and p["prior"] == file_digest(Path(policy.prior.__file__))
        and p["original"] == file_digest(reference.reference.FITS / "plan.json")
    )
    previous, ids = reference.load()
    models = {}
    weights = {}
    for mode in p["modes"]:
        ckpt = FITS / (mode + "_3000.pt")
        meta = read(ckpt.with_suffix(".json"))
        assert meta["plan"] == file_digest(path) and meta["sha"] == file_digest(ckpt)
        val = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert (
            val["plan"] == meta["plan"]
            and val["seed"] == SEED
            and val["mode"] == mode
            and val["step"] == 3000
        )
        model = policy.Model()
        model.load_state_dict(val["state"])
        models[mode] = model.eval().requires_grad_(False).to(device="cuda", memory_format=torch.channels_last)
        weights[mode] = meta["sha"]
    models["innovation"] = previous["innovation"]
    weights["innovation"] = ids["innovation"]
    return models, weights


def resize(images):
    return np.stack([cv2.resize(y, (112, 112), interpolation=cv2.INTER_LINEAR) for y in images])


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, heads):
        super().__init__(net, ssl, kind)
        assert kind in KINDS
        self.head = heads.get(kind, heads["chord"])

    def image(self, x):
        return self.head.encoder(torch.from_numpy(resize(x)).cuda())

    @torch.inference_mode()
    def plan(self, x, g, axes):
        initial = self.steps == 0
        direct = self.kind == "direct"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=not direct):
            encode = self.encode if direct else self.image
            z = encode(x)
            if initial:
                self.g = encode(g)
                self.previous = z
                self.last = z.new_zeros(1, 4, 8)
            mask = z.new_zeros(1, 8)
            mask[:, :axes] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if direct:
                h = max(2, min(6, (53 - self.steps) // 4))
                flow = self.net.flow
                context = flow.encode_context(
                    z, self.g, z - self.previous, mask, z.new_full((1,), h / 8), self.last
                )
                cmd = flow.sample(context, mask, k=2, steps=8)[:, 0, 0].float()
            else:
                valid = z.new_full((1, 1), float(not initial))
                cmd = self.head(self.previous, z, self.g, self.last, mask, valid, self.kind)
        self.events.append(dict(t=self.steps, history=not initial))
        self.steps += 4
        self.last = cmd.float()
        self.previous = z
        return self.last[:, :, :axes].contiguous().cpu().numpy()
