"""A common goal potential in frozen 32-proposal control.

Only the goal image determines the learned importance weights. No online
optimization or task hints. Preserve the same cost scale as the incumbent.
"""

from pathlib import Path

import torch
from torch.nn import functional as F

from . import omni_v12_ordinal as proposal
from . import omni_v12_ordinal_fit as training
from . import omni_v12_recourse as base
from .omni_v12_cache import file_digest

WIDTH = base.WIDTH
LENGTH = base.LENGTH
PREFIX = 28
SEEDS = training.SEEDS
KINDS = ["open"] + [f"{k}_{s}" for s in SEEDS for k in ("ordinal", "rolled")]


def load():
    read = training.source.f.read
    path = training.OUT / "plan.json"
    plan = read(path)
    assert plan["method"] == file_digest(Path(proposal.__file__)) and plan["code"] == file_digest(
        Path(training.__file__)
    )
    assert plan["model"] == training.source.get.WEIGHT
    models = {}
    hashes = {}
    for s in SEEDS:
        ck = training.OUT / f"seed_{s}.pt"
        r = read(ck.with_suffix(".json"))
        assert r["plan"] == file_digest(path) and r["sha"] == file_digest(ck) and r["seed"] == s
        snapshot = torch.load(ck, weights_only=True, map_location="cpu")
        assert snapshot["plan"] == r["plan"] and snapshot["seed"] == s
        a = proposal.Ordinal()
        a.load_state_dict(snapshot["state"])
        models[s] = a.cuda().eval().requires_grad_(False)
        hashes[str(s)] = r["sha"]
    return models, hashes


def score(z, g, pred, uncertainty, commands, weights):
    if weights is None:
        return base.score(z, g, pred, uncertainty, commands)
    w = proposal.combine(z, g, weights)
    distance = ((pred - g).float().square().mean(-1) * w).mean(-1)
    jitter = commands.flatten(1, 2).diff(dim=1).square().mean((1, 2))
    return (
        distance.amin(1)
        + 0.25 * distance[:, -1]
        + 0.08 * distance.mean(1)
        + 0.25 * uncertainty
        + 0.008 * jitter
    )


def predict(net, z, g, vel, mask, last, remaining, directions):
    kind = "open"
    n = WIDTH
    h = max(2, min(6, (remaining + 3) // 4))
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    u, tails = base.pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    repeat = lambda x: x.expand(n, *x.shape[1:])
    masks = repeat(mask)
    a, b = net.world.step_twin(repeat(z), repeat(vel), u, masks)
    p = F.layer_norm((a + b) * 0.5, (z.shape[-1],))
    future = net.flow.encode_context(p, repeat(g), p - z, masks, z.new_full((n,), max(1, h - 1) / 8), u)
    corrections = net.flow.sample(future, masks, k=1, steps=8)[:, 0, : LENGTH - 1].float()
    r = base.continue_from(tails, corrections, kind)
    pred, ta, tb = net.world.rollout_twin(p, p - z, r, masks)
    sequence = torch.cat([p[:, None], pred], 1).float()
    cmds = torch.cat([u[:, None], r], 1)
    unc = (
        (a - b).float().square().mean((1, 2)) + (ta - tb).float().square().mean((1, 2, 3)) * (LENGTH - 1)
    ) / LENGTH
    with torch.amp.autocast("cuda", enabled=False):
        value = score(z, g, sequence, unc, cmds, directions)
    pick = int(value.argmin())
    return u[pick], dict(
        pick=int(pick),
        cost=value[[0, pick]].tolist(),
        correction=float((tails - corrections).square().mean()),
    )


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, models):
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
        mask[:, :axes] = 1.0
        if self.steps == 0:
            self.basis = None
        if self.steps == PREFIX and self.kind != "open":
            name, s = self.kind.split("_")
            self.basis = self.models[int(s)](self.g.float())
            if name == "rolled":
                self.basis = self.basis.roll(self.basis.shape[1] // 2, 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = predict(
                self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, self.basis
            )
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        if evt is not None:
            self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
