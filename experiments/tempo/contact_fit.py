"""Fit the contact-aligned action proposal using six independent practice shards."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha
from fiber.pro.search import error

from .arrival import inputs
from .impact import OUT, POST, H, Impact, pack
from .learn import pool
from .practice import BATCH, ROOT, STEPS, TRAIN

SHARDS = ("round1", "edge", "round2", "sprint", "round3", "stretch")


def motions(z):
    """A proxy for contact from consecutive measurements of the object."""
    shift = (z[..., 1:, 2:4] - z[..., :-1, 2:4]).norm(dim=-1)
    spin = (z[..., 1:, 4:6] - z[..., :-1, 4:6]).norm(dim=-1)
    return (shift > 0.95) | (spin > 0.048)


def align(x, g, b, u, active, pseudo):
    """Index every recorded prefix by the first tap causing visible motion."""
    device = x.device
    j = torch.arange(len(x), device=device)[:, None]
    t = torch.arange(STEPS, device=device)[None]
    later = t[:, None, :] >= t[..., None]
    d, a = error(x[:, 1:], g[:, None])
    hit = (d <= 8.25) & (a < 0.33)
    first = torch.where(later & hit[:, None, :], t + 1, STEPS + 1).amin(-1)
    finish = (t + 16).minimum(first).clamp_max(STEPS)
    # Relabel a truncated recording only with a goal visibly reached. This
    # uses the original request for complete attempts in most of the data.
    original = (first == finish) & (~pseudo)
    goal = torch.where(original[..., None], g[:, None], x[j, finish, :6])
    before = torch.where(later & motions(x)[:, None, :], t, STEPS).amin(-1)
    k = before - t
    anchor = x[j, before, :2]
    mid = x[j, t + k // 2, :2]
    previous = u[j, (before - 1).clamp_min(0)]
    times = before[..., None] + torch.arange(POST, device=device)
    future = F.pad(u, (0, 0, 0, POST))[j[..., None], times]
    follow = torch.where((times < finish[..., None])[..., None], future, 0.0)
    now = x[:, :-1]
    target = pack(now, goal, anchor, mid, previous, k, finish - t, follow)
    z = inputs(now, goal, b[:, None])
    d, a = error(now, goal)
    eligible = active & (before < finish) & (k < H) & ((d > 8.25) | (a >= 0.33))
    # This information is only used for counting, splitting and auditing.
    return z, target, eligible, original, k


def data(name, device, root):
    x, g, b, u, active, _, _ = pool(root / name, device)
    alternate = torch.rand(active.shape, device=device) < 0.12
    z, y, eligible, original, k = align(x, g, b, u, active, alternate)
    require(torch.isfinite(z).all() and torch.isfinite(y).all(), "Nonfinite records")
    train = torch.arange(len(x), device=device)[:, None] < BATCH * TRAIN
    count = eligible & train
    stats = dict(
        examples=int(count.sum()),
        original_goals=int((count & original).sum()),
        validation=int((eligible & ~train).sum()),
        before_contact=torch.bincount(k[count], minlength=H).tolist(),
    )
    return ((z[count], y[count]), (z[eligible & ~train], y[eligible & ~train]), stats)


def loss(model, z, y):
    noise = torch.randn_like(y)
    t = torch.rand_like(y[..., :1])
    pred = model(z, torch.lerp(noise, y, t), t)
    err = (pred - y + noise).square()
    return torch.stack([err[..., :2].mean(), err[..., 2:8].mean(), err[..., 8:].mean()])


def fit(seed, steps, batch, out, device, root):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"impact_{seed}.pt"
    require(not path.exists(), str(path))
    started = time.monotonic()
    source = {s: sha(root / s / "practice.json") for s in SHARDS}
    parts = [data(s, device, root) for s in SHARDS]
    counts = {s: v[2] for s, v in zip(SHARDS, parts, strict=True)}
    train, valid = [
        tuple(torch.cat(fields, 0) for fields in zip(*[p[i] for p in parts], strict=True))
        for i in (0, 1)
    ]
    del parts
    perm = torch.randperm(len(valid[0]), device=device)[:16384]
    valid = tuple(v[perm] for v in valid)
    model = Impact().to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    ema = list(teacher.parameters())
    lr = 0.0013
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.014, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.07, cycle_momentum=False
    )
    print(
        "contact prefixes", len(train[0]), "parameters", sum(p.numel() for p in params), flush=True
    )

    def grad():
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(train[0]), (batch,), device=device)
        value = loss(model, train[0][idx], train[1][idx])
        (0.25 * value[0] + 0.32 * value[1] + 0.43 * value[2]).backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        return value.detach()

    cap = None
    total = torch.zeros(3, device=device)
    n = 0
    log = []
    for i in range(steps):
        if i == 8 and device == "cuda":
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                value = grad()
        if cap is None:
            value = grad()
        else:
            cap.replay()
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.012, 1.0 / (i + 1)))
            total += value
            n += 1
            if i % 1000 == 0 or i + 1 == steps:
                with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                    torch.manual_seed(172)
                    val = loss(teacher, *valid)
                require(torch.isfinite(total + val).all(), "Divergence")
                elapsed = round(time.monotonic() - started, 2)
                log.append(
                    dict(
                        step=i, train=(total / n).tolist(), validation=val.tolist(), seconds=elapsed
                    )
                )
                print(i, "validation", *(round(v, 5) for v in val.tolist()), elapsed, flush=True)
                total.zero_()
                n = 0
    record = dict(
        kind="impact",
        model=teacher.state_dict(),
        data=source,
        counts=counts,
        seed=seed,
        batch=batch,
        lr=lr,
        steps=steps,
        step=steps - 1,
        log=log,
    )
    with path.open("xb") as f:
        torch.save(record, f)
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=26000)
    cli.add_argument("--batch", type=int, default=2048)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--root", type=Path, default=ROOT.parent)
    fit(**vars(cli.parse_args()))
