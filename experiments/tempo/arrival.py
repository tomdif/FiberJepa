"""Predict arrival-time uncertainty relative to free travel.

A distribution over observed arrival times gives a monotone deadline score.
Intervals that run past the end of practice are right-censored. A pose that
briefly enters then leaves is still an observed entry, not a verified hold.
Only independently collected RGB practice and actions are used here.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn

from experiments.transfer.records import require, sha
from fiber.pro.model import local
from fiber.pro.search import error, unit
from fiber.tempo.features import axes, encode, features
from fiber.tempo.model import Layer
from fiber.tempo.search import TempoSearch

from .learn import pool
from .practice import BATCH, ROOT, TRAIN

SHARDS = ("round1", "edge", "round2", "sprint", "round3", "stretch")
EXTRA = 16


def inputs(x, g, boxes):
    """Approximate the remaining travel and expose the two axes separately."""
    z = encode(x, g, boxes)
    delta = g[..., 2:4] - x[..., 2:4]
    vector, mirror = axes(x, g)
    staged = x[..., 2:4] - 22.0 * unit(delta)
    coast = x[..., 6:8] * 4.87 - x[..., 8:10] * 0.03
    leg = staged - (x[..., :2] + coast)

    def travel(d):
        return d.abs().amax(-1, keepdim=True) / 17.8

    approach = travel(leg)
    push = travel(delta)
    estimate = approach + push
    route = local(leg, vector) * mirror
    angle = local(g[..., 4:6], x[..., 4:6])
    wait = torch.atan2(angle[..., 1:], angle[..., :1]).abs() / 0.48
    norm = (approach + push).clamp_min(0.15)
    arrive = travel(leg + delta)

    def slack(v):
        return (v.abs().amax(-1, keepdim=True) - v.abs().amin(-1, keepdim=True)) / 17.8

    # Horizontal and vertical speed saturate independently.
    extra = torch.cat(
        [
            estimate / 12,
            approach / 6,
            push / 6,
            arrive / 6,
            slack(leg) / 5,
            slack(delta) / 5,
            (estimate - arrive) / 6,
            wait / 4,
            wait / norm.clamp_min(1),
            route / 80,
            local(unit(leg), vector) * mirror,
            local(coast, vector) * mirror / 5,
            (wait - push).clamp(-4, 4) / 4,
        ],
        -1,
    )
    return torch.cat([z, extra], -1)


class Arrival(nn.Module):
    """Mixture of logistic CDFs for residual arrival time after free travel."""

    def __init__(self, width=192, modes=6):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(features() + EXTRA, width),
            *[Layer(width) for _ in range(4)],
            nn.LayerNorm(width),
            nn.Linear(width, modes * 3),
        )
        self.register_buffer("ticks", torch.arange(1, 17, dtype=torch.float32))

    def forward(self, z):
        shift, uncertainty, log_weight = self.layers(z).chunk(3, -1)
        anchor = 12 * z[..., -EXTRA : -EXTRA + 1]
        center = anchor + shift * 2
        width = 0.078 + torch.nn.functional.softplus(uncertainty - 1.25)
        prob = ((self.ticks - center[..., None]) / width[..., None]).sigmoid()
        return (prob * log_weight.softmax(-1)[..., None]).sum(-2)


def losses(prob, truth, valid):
    # The observed window for a miss is from the current frame to the
    # last recorded future. A hit has an exact first-entry time.
    before = torch.nn.functional.pad(prob[..., :-1], (1, 0))
    target = torch.diff(truth, dim=-1, prepend=torch.zeros_like(truth[..., :1]))
    availability = (valid.sum(-1).long() - 1).clamp_min(0)
    survival = 1.0 - prob.gather(-1, availability[..., None]).squeeze(-1)
    observed = (target * (prob - before)).sum(-1)
    chance = torch.where(target.sum(-1) > 0, observed, survival)
    nll = -(chance + 1e-7).log().mean()
    brier = ((prob - truth).square() * valid).sum() / valid.sum()
    return torch.stack([nll, brier])


def data(shard, device):
    x, g, box, _, active, reached, valid = pool(ROOT.parent / shard, device)
    z = inputs(x[:, :-1], g[:, None], box[:, None])
    mask = torch.arange(len(x), device=device)[:, None] < TRAIN * BATCH
    require(torch.isfinite(z).all() and z.shape[-1] == features() + EXTRA, "Invalid features")
    return tuple(
        tuple(v[keep] for v in (z, reached, valid)) for keep in (mask & active, ~mask & active)
    )


def train(seed, steps, batch, out, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"arrival_{seed}.pt"
    require(not path.exists(), "Existing model")
    start = time.monotonic()
    shards = [data(name, device) for name in SHARDS]
    learn, test = [
        tuple(torch.cat(rows) for rows in zip(*parts, strict=True))
        for parts in zip(*shards, strict=True)
    ]
    del shards
    n = len(learn[0])
    print("Arrivals", n, "held out", len(test[0]), flush=True)
    sel = torch.randperm(len(test[0]), device=device)[:24576]
    valid = tuple(v[sel] for v in test)
    del test
    model = Arrival().to(device)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    teacher = list(avg.parameters())
    optim = torch.optim.AdamW(params, lr=0.0014, weight_decay=0.018, fused=device == "cuda")
    cycle = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.0014, steps, pct_start=0.07, cycle_momentum=False
    )

    def step():
        optim.zero_grad(set_to_none=True)
        select = torch.randint(n, (batch,), device=device)
        z, truth, seen = [v[select] for v in learn]
        measures = losses(model(z), truth, seen)
        value = measures[0] + 7.5 * measures[1]
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.4)
        return measures.detach()

    graph = None
    total = torch.zeros(2, device=device)
    count = 0
    log = []
    for i in range(steps):
        if i == 10 and device == "cuda":
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss = step()
        if graph is None:
            loss = step()
        else:
            graph.replay()
        optim.step()
        cycle.step()
        with torch.no_grad():
            torch._foreach_lerp_(teacher, params, max(0.011, 1 / (i + 1)))
            total += loss
            count += 1
            if i % 1000 == 0 or i + 1 == steps:
                scores = losses(avg(valid[0]), *valid[1:])
                require(torch.isfinite(scores).all() and torch.isfinite(total).all(), "Bad loss")
                info = dict(
                    step=i,
                    train=(total / count).tolist(),
                    heldout=scores.tolist(),
                    seconds=round(time.monotonic() - start, 2),
                )
                print(info, flush=True)
                log.append(info)
                count = 0
                total.zero_()
    with path.open("xb") as f:
        torch.save(
            dict(
                seed=seed,
                steps=steps,
                batch=batch,
                model=avg.state_dict(),
                history=log,
                source={k: sha(ROOT.parent / k / "practice.json") for k in SHARDS},
            ),
            f,
        )
    print(path, sha(path), flush=True)


def load(seed, device):
    d = torch.load(f"models/relay/arrival_{seed}.pt", map_location="cpu", weights_only=True)
    require(d["seed"] == seed and d["history"][-1]["step"] == d["steps"] - 1, "Incomplete model")
    net = Arrival()
    net.load_state_dict(d["model"])
    return net.eval().requires_grad_(False).to(device)


class Arrivals(TempoSearch):
    def __init__(self, original, seed, mode):
        super().__init__(original.m, original.flow, original.critic)
        self.mode = mode
        self.clock = None if mode == "priority" else load(seed, self.device)
        if mode == "early_read":
            self.steps = torch.tensor([0, 1, 2, 4, 7], device=self.device)

    def remaining(self, y, g):
        b = len(y)
        state = y[:, :, self.steps]
        z = inputs(state, g[:, None, None], self.boxes(b)[:, None, None])
        if self.clock is not None:
            prob = self.clock(z)
        if self.mode in ("priority", "dual_read", "early_read"):
            standard = self.critic(z[..., :-EXTRA]).sigmoid()
            prob = standard if self.clock is None else torch.lerp(standard, prob, 0.55)
        dist, turn = error(y, g[:, None, None])
        ok = ((dist <= 8.25) & (turn < 0.33)).float().cumsum(-1)[:, :, self.steps] > 0
        left = self.left - self.steps - 1
        weights = (left > 0).float() * self.ws
        idx = (left.clamp(1, 16).long() - 1)[None, None, :, None]
        timely = prob.gather(-1, idx.expand(*prob.shape[:-1], 1)).squeeze(-1)
        tail = 1.0 - prob[..., -1]
        steps = (1.0 - prob).sum(-1) + 4.0 * tail
        if self.mode in ("priority", "risk_read"):
            score = steps - 4.2 * torch.log(0.045 + 0.955 * timely)
        else:
            score = steps + 5.5 * (1.0 - timely)
        return (torch.where(ok, 0.0, score) * weights).sum(-1) / weights.sum().clamp_min(0.25)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--out", type=Path, default=Path("models/relay"))
    p.add_argument("--device", default="cuda")
    train(**vars(p.parse_args()))
