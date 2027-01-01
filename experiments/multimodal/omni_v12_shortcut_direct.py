"""Single joint student for each kind of offline shortcut supervision."""

from pathlib import Path

import torch

from . import omni_v12_recourse as base
from . import omni_v12_shortcut_fit as training
from . import omni_v12_transport_direct as parent
from .omni_v12_cache import file_digest

policy = training.policy
KINDS = ["direct", "transport", "short", "polished"]
SEED = 42
PREFIX = 0
WIDTH = 0
LENGTH = 0


def load():
    path = training.OUT / "plan.json"
    spec = training.read(path)
    assert spec["code"] == file_digest(Path(training.__file__)) and spec["policy"] == file_digest(
        Path(policy.__file__)
    )
    assert spec["model"] == training.cache.training.cache.clips.get.WEIGHT
    old, ids = parent.load()
    models = {"transport": old["transport"]}
    hashes = {"transport": ids["transport"]}
    for k in KINDS[2:]:
        ck = training.OUT / k / f"seed_{SEED}.pt"
        info = training.read(ck.with_suffix(".json"))
        assert info["plan"] == file_digest(path) and info["sha"] == file_digest(ck)
        cp = torch.load(ck, map_location="cpu", weights_only=True)
        assert cp["plan"] == info["plan"] and cp["seed"] == SEED and cp["kind"] == k
        model = policy.Innovation()
        model.load_state_dict(cp["state"])
        models[k] = model.cuda().eval().requires_grad_(False)
        hashes[k] = info["sha"]
    return models, hashes


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, heads):
        super().__init__(net, ssl, kind)
        self.heads = heads

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1 and self.kind in KINDS
        z = self.encode(x)
        if self.steps == 0:
            self.previous = z
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1.0
        velocity = z - self.previous
        h = max(2, min(6, (53 - self.steps) // 4))
        flow = self.net.flow
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if self.kind == "direct":
                context = flow.encode_context(z, self.g, velocity, mask, z.new_full((1,), h / 8), self.last)
                command = flow.sample(context, mask, k=2, steps=8)[:, 0, 0].float()
            else:
                options = policy.prior.library(flow, z, self.g, velocity, self.last, mask)
        event = dict(horizon=h, contexts=1 if self.kind == "direct" else policy.prior.NCTX)
        if self.kind != "direct":
            features = policy.prior.summary(z, self.g, velocity, options, self.last)
            displacement = policy.describe(self.previous, z, self.g)
            inputs, options = policy.assemble(features, options, displacement, "transport")
            command, weights, update = self.heads[self.kind](inputs, options, mask)
            event.update(
                weights=weights[0].tolist(),
                actions=options[0, :, :, :axes].tolist(),
                update=update[0, :, :axes].tolist(),
                spatial=inputs[0, -policy.FEATURES :].tolist(),
                sense=inputs[0, :6].tolist(),
            )
        self.events.append(event)
        self.last = command
        self.previous = z
        self.steps += 4
        return command[:, :, :axes].contiguous().cpu().numpy()
