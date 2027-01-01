"""Downweight patches that respond immediately to commands.
One rule across all domains with no identifier or goal metadata.
"""

import numpy as np
import torch

from . import omni_v12_retrace_policy as retrace

scoring = retrace.scoring
training = retrace.training
load = retrace.load
resize = retrace.resize
base = retrace.base
WIDTH, LENGTH, PREFIX = retrace.WIDTH, retrace.LENGTH, 0
SEEDS = training.SEEDS
KINDS = ["open"] + [f"early_{s}" for s in SEEDS] + ["shift_42", "invert_42", "flat_42"]


def weight(output, kind, z, g):
    assert kind in ("early", "shift", "invert", "flat")
    v = retrace.relevance(output, "early")
    if kind == "shift":
        return v.roll(128, 1)
    if kind == "invert":
        return v.reciprocal()
    if kind == "flat":
        delta = (z.float() - g.float()).square().mean(-1)
        return (0.20 + 0.80 * delta / delta.mean(-1, keepdim=True).clamp_min(1.0e-5)).reciprocal()
    return v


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
            w = weight(out, name, z, self.g)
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
