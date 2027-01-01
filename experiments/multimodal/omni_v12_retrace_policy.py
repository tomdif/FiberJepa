"""Use a single-frame predictability map to defer reversible changes.

The two channels give a local estimated effect of retracing and a
distribution of early response. They are evaluated on the current and
goal images, without previous commands or an environment identifier.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_ordinal_plan as scoring
from . import omni_v12_retrace_fit as training
from .omni_v12_cache import file_digest

base = scoring.base
WIDTH = scoring.WIDTH
LENGTH = scoring.LENGTH
PREFIX = 0
SEEDS = training.SEEDS
KINDS = ["open"] + [f"{k}_{seed}" for seed in SEEDS for k in ("defer", "shift")] + ["early_42", "invert_42"]


def load():
    path = training.OUT / "plan.json"
    p = training.read(path)
    digest = file_digest(path)
    assert p["seeds"] == SEEDS and p["net"] == file_digest(Path(training.model.__file__))
    assert p["code"] == file_digest(Path(training.__file__))
    nets = {}
    ids = {}
    for seed in SEEDS:
        src = training.OUT / f"seed_{seed}.pt"
        info = training.read(src.with_suffix(".json"))
        assert info["seed"] == seed and info["plan"] == digest and info["sha"] == file_digest(src)
        obj = torch.load(src, map_location="cpu", weights_only=True)
        assert obj["seed"] == seed and obj["plan"] == digest
        net = training.model.Net()
        net.load_state_dict(obj["state"], strict=True)
        nets[seed] = net.eval().requires_grad_(False).cuda()
        ids[str(seed)] = info["sha"]
    return nets, ids


def relevance(outputs, kind):
    assert outputs.shape == (2, 2, 16, 16)
    assert kind in ("defer", "shift", "early", "invert")
    # Evidence from either endpoint matters if the region is absent
    # at the other end. No tuning to the image scale or environment.
    contrast = outputs[:, 0].float().flatten(1).tanh()
    density = outputs[:, 1].float().flatten(1).softmax(1) * 256.0
    speed = density / (1.0 + density)
    evidence = speed if kind == "early" else speed * contrast
    index = evidence.abs().argmax(0, keepdim=True)
    signed = evidence.gather(0, index)
    if kind == "shift":
        signed = signed.roll(128, 1)
    if kind == "invert":
        signed = -signed
    return (-1.5 * signed).exp()


def resize(x):
    return cv2.resize(x[0], (112, 112), interpolation=cv2.INTER_LINEAR)


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, models):
        assert kind in KINDS
        super().__init__(net, ssl, kind)
        self.models = models

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
            self.previous = z
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        w = None
        if self.kind != "open":
            name, seed = self.kind.split("_")
            both = torch.from_numpy(np.stack([resize(x), resize(g)])).to(z.device)
            out = self.models[int(seed)](both)
            w = relevance(out, name)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = scoring.predict(
                self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, w
            )
        if w is not None:
            evt["map"] = [float(w.min()), float(w.max()), float(w.std())]
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
