"""Use a shared density of visible motion in the frozen 32-proposal planner."""

import torch

from . import omni_v12_mass_views as views
from . import omni_v12_retrace_policy as ref

base = ref.base
scoring = ref.scoring
resize = ref.resize
PREFIX = 0
WIDTH, LENGTH = ref.WIDTH, ref.LENGTH
training = views.fit
load = views.load
KINDS = ["open", "carry_42", "carry_3072", "carry_3073", "uniform_42", "shift", "static", "simple"]


def weights(q, shift=False):
    assert q.shape == (2, 256)
    # Reuse the original discount with the larger response at either endpoint.
    strength = q.float().amax(0, keepdim=True) * 256.0
    signed = strength / (1.0 + strength)
    v = (-1.5 * signed).exp()
    return v.roll(128, 1) if shift else v


def forecast(models, kind, x, g, old):
    now = torch.stack([x, g])
    prev = now if old is None or kind == "static" else torch.stack([old, g])
    has = torch.zeros((2, 1), dtype=torch.float32, device=x.device)
    if old is not None and kind != "static":
        has[0] = 1
    if kind == "simple":
        pred = training.model.priors(now, prev, has)[-1]
    else:
        key = "carry_42" if kind in ("static", "shift") else kind
        pred = models[key](now, prev, has)
    return weights(pred, kind == "shift")


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, models):
        assert kind in KINDS
        super().__init__(net, ssl, kind)
        self.models = models
        self.cache = []

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
            self.previous = z
            self.goal = torch.from_numpy(resize(g)).to(z.device)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        w = None
        if self.kind != "open":
            now = torch.from_numpy(resize(x)).to(z.device)
            old = self.cache[-2] if len(self.cache) >= 2 else None
            w = forecast(self.models, self.kind, now, self.goal, old)
            self.cache = (self.cache + [now])[-2:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = scoring.predict(
                self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, w
            )
        if w is not None:
            evt["map"] = [float(w.min()), float(w.max()), float(w.std())]
            evt["past"] = self.steps - 8 if self.steps >= 8 and self.kind != "static" else None
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
