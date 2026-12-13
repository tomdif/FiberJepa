"""Learn a distribution over impulse budgets and paths within those budgets.

Each training target is a command prefix whose end was observed during
independent practice. Besides the original image goal we use alternate goals
within a conservative tolerance of an observed pose. We never relabel an
unobserved outcome. An entry observation need not imply a full hold.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.transfer.records import require, sha
from fiber.pro.model import local, rot
from fiber.pro.search import circle, error, unit
from fiber.tempo.features import axes, commands, coordinates, encode, features
from fiber.tempo.model import Inverse
from fiber.tempo.timing import DIM, timing
from fiber.tempo.transport import rebalance

from .arrival import EXTRA, SHARDS, inputs
from .learn import pool
from .practice import BATCH, ROOT, STEPS, TRAIN

HORIZON = 14


def pack(actions, k):
    """Represent a prefix by a scaled mean and its zero-sum deviations."""
    mask = (torch.arange(HORIZON, device=k.device) < k[..., None])[..., None]
    average = (actions * mask).sum(-2, keepdim=True) / k[..., None, None]
    return torch.cat([average * 3.0, (actions - average) * mask], -2)


def unpack(z, k, basis, mirror):
    """Decode a proposed budget, respecting table-axis command limits."""
    world = commands(z, basis, mirror)
    mask = (torch.arange(HORIZON, device=k.device) < k[..., None])[..., None]
    mean = (world[..., :1, :] / 3.0).clamp(-1.0, 1.0)
    reference = mean * mask
    return rebalance(reference, mean + world[..., 1:, :], k)


def margin(now, observed, random):
    """Sample an alternate goal near an observed pose.

    Many fast attempts use the near edge of the tolerated region. Put
    the observed pose on that edge more frequently than the far edge.
    """
    delta = observed[..., 2:4] - now[..., 2:4]
    heading = unit(delta * delta.abs().square())
    s = local(observed[..., 4:6], now[..., 4:6])
    sign = torch.where(s[..., 1:] >= 0, 1.0, -1.0)
    jitter = circle((random[..., 0:1] - 0.5) * 6.28319)
    shift = unit(0.77 * heading + 0.48 * jitter)
    shift = torch.where(random[..., 1:2] < 0.32, jitter, shift)
    distance = 7.65 * random[..., 2:3].pow(0.38)
    turn = (1.4 * random[..., 3:4] - 0.4) * 0.31 * sign
    direction = rot(observed[..., 4:6], circle(turn))
    return torch.cat([observed[..., :2], observed[..., 2:4] + distance * shift, direction], -1)


def practice(name, device):
    x, g, b, u, active, _, _ = pool(ROOT.parent / name, device)
    d, a = error(x[:, 1:], g[:, None])
    ok = (d <= 8.25) & (a < 0.33)
    j = torch.arange(len(x), device=device)[:, None]
    t = torch.arange(STEPS, device=device)[None]
    candidates = t + 1
    first = torch.where(ok[:, None, :] & (candidates > t[..., None]), candidates, STEPS + 1).amin(
        -1
    )
    # Include valuable early phases of long trips, even when the original
    # rollout never got close enough to the requested goal.
    rand = torch.rand(len(x), STEPS, 6, device=device)
    span = (first - t).clamp_max(HORIZON + 2)
    early = (2 + rand[..., 4] * span).long().clamp(2, HORIZON + 2)
    stop = torch.where(rand[..., 5] < 0.40, t + early, first)
    stop = torch.minimum(stop, torch.minimum(t + HORIZON + 2, torch.full_like(t, STEPS)))
    truth = x[j, stop, :6]
    goal = margin(x[:, :-1], truth, rand)
    keep = (stop == first) & (rand[..., 5] > 0.65)
    requested = torch.where(keep[..., None], g[:, None], goal)
    # Use the first actual visual entry into this particular tolerance set.
    dist, ang = error(x[:, None, 1:], requested[:, :, None])
    inside = (dist <= 8.25) & (ang < 0.33) & (candidates > t[..., None])
    finish = torch.where(inside, candidates, STEPS + 1).amin(-1)
    require((finish <= stop).all(), "An alternate goal must be supported by a practice pose")
    when = (finish - t).float()
    r, q = error(x[:, :-1], requested)
    mask = active & ((r > 8.25) | (q >= 0.33)) & (when > 0)
    z = torch.cat(
        [inputs(x[:, :-1], requested, b[:, None]), timing(x[:, :-1], requested, when)], -1
    )
    k = when.long().clamp_max(HORIZON)
    idx = t[..., None] + torch.arange(HORIZON, device=device)
    y = F.pad(u, (0, 0, 0, HORIZON - 1))[:, idx[0]]
    target = pack(coordinates(y, *axes(x[:, :-1], requested)), k).flatten(-2)
    require(torch.isfinite(target).all() and torch.isfinite(z).all(), "Finite training features")
    split = j < TRAIN * BATCH
    return tuple((z[mask & part], target[mask & part]) for part in (split, ~split))


class MarginFlow(Inverse):
    def __init__(self):
        super().__init__(features() + EXTRA + DIM, width=256, depth=4, steps=HORIZON + 1)

    def propose(self, x, g, b, noise, when, steps):
        context = inputs(x, g, b)[:, None].expand(-1, noise.shape[1], -1)
        extra = timing(x[:, None], g[:, None], when)
        context = self.context(torch.cat([context, extra], -1))
        z = noise
        for i in range(steps):
            time = torch.full_like(z[..., :1], (i + 0.10) / steps)
            z = z + self.velocity(context, z, time) / steps
        basis, mirror = axes(x, g)
        k = when.long().clamp(1, HORIZON)
        return unpack(z.unflatten(-1, (HORIZON + 1, 2)), k, basis[:, None], mirror[:, None])


def losses(net, z, u):
    v = torch.randn_like(u)
    t = torch.rand_like(u[..., :1])
    latent = torch.lerp(v, u, t)
    err = (net(z, latent, t) - u + v).square()
    return torch.stack([err[..., :2].mean(), err[..., 2:].mean()])


def train(seed, steps, batch, out, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    out.mkdir(exist_ok=True, parents=True)
    file = out / f"margin_{seed}.pt"
    require(not file.exists(), "Existing model")
    start = time.monotonic()
    shards = [practice(k, device) for k in SHARDS]
    learn, test = [
        tuple(torch.cat(rows) for rows in zip(*parts, strict=True))
        for parts in zip(*shards, strict=True)
    ]
    del shards
    print("Paths", len(learn[0]), "held out", len(test[0]), flush=True)
    sel = torch.randperm(len(test[0]), device=device)[:12288]
    valid = tuple(v[sel] for v in test)
    del test
    model = MarginFlow().to(device)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    teacher = list(avg.parameters())
    optim = torch.optim.AdamW(params, lr=0.0013, weight_decay=0.014, fused=device == "cuda")
    cycle = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.0013, steps, pct_start=0.07, cycle_momentum=False
    )

    def step():
        optim.zero_grad(set_to_none=True)
        idx = torch.randint(len(learn[0]), (batch,), device=device)
        measures = losses(model, learn[0][idx], learn[1][idx])
        value = 0.14 * measures[0] + measures[1]
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        return measures.detach()

    cap = None
    total = torch.zeros(2, device=device)
    count = 0
    history = []
    for i in range(steps):
        if i == 10 and device == "cuda":
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                loss = step()
        if cap is None:
            loss = step()
        else:
            cap.replay()
        optim.step()
        cycle.step()
        with torch.no_grad():
            torch._foreach_lerp_(teacher, params, max(0.012, 1 / (i + 1)))
            total += loss
            count += 1
            if i % 1000 == 0 or i + 1 == steps:
                with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                    torch.manual_seed(197)
                    score = losses(avg, *valid)
                require(torch.isfinite(score).all() and torch.isfinite(total).all(), "Bad loss")
                info = dict(
                    step=i,
                    train=(total / count).tolist(),
                    heldout=score.tolist(),
                    seconds=round(time.monotonic() - start, 2),
                )
                print(info, flush=True)
                history.append(info)
                total.zero_()
                count = 0
    with file.open("xb") as f:
        torch.save(
            dict(
                seed=seed,
                steps=steps,
                batch=batch,
                model=avg.state_dict(),
                history=history,
                source={k: sha(ROOT.parent / k / "practice.json") for k in SHARDS},
            ),
            f,
        )
    print(file, sha(file), flush=True)


class Request:
    def __init__(self, search, seed, mode):
        self.search = search
        self.old = search.flow
        self.mode = mode
        raw = torch.load(f"models/relay/margin_{seed}.pt", map_location="cpu", weights_only=True)
        require(
            raw["seed"] == seed and raw["history"][-1]["step"] == raw["steps"] - 1,
            "Incomplete model",
        )
        flow = MarginFlow()
        flow.load_state_dict(raw["model"])
        self.model = flow.eval().requires_grad_(False).to(search.device)

    def sample(self, x, g, boxes, noise, n):
        B, D, _ = noise.shape
        if n == 5 and self.mode in ("open_margin", "replace_routes"):
            return self.old.sample(x, g, boxes, noise, n)
        if n == 7 and self.mode == "late_margin":
            return self.old.sample(x, g, boxes, noise, n)
        prob = self.search.critic(encode(x, g, boxes)).sigmoid()
        # Use new independent draws for the two budget coordinates.
        extra = torch.randn((B, D, 2), device=noise.device)
        z = torch.cat((extra, noise), -1)
        grid = (torch.arange(D, device=x.device) + 0.5) / D
        u = grid[None] if D > 1 else torch.rand((B, 1), device=x.device)
        target = 0.015 + 0.61 * u
        when = (prob[:, None] < target[..., None]).float().sum(-1) + 1.0
        if n == 7:
            when = torch.minimum(when, self.search.left.clamp_min(1))
        if self.mode == "quick_margin":
            when = (when - 1.0).clamp_min(1.0)
        path = self.model.propose(x, g, boxes, z, when, n)
        if self.mode in ("margin", "mix_margin", "open_margin", "late_margin"):
            path = path / 1.23  # The parent solver multiplies proposals by 1.23.
        if self.mode == "mix_margin":
            a = self.old.sample(x, g, boxes, noise, n)
            use = (torch.arange(D, device=x.device) % 2 == 1)[None] if D > 1 else u < 0.5
            path = torch.where(use[..., None, None], path, a)
        return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=29500)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--out", type=Path, default=Path("models/relay"))
    p.add_argument("--device", default="cuda")
    train(**vars(p.parse_args()))
