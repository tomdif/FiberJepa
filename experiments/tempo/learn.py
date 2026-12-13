"""Learn time estimates and subgoal proposals on synthetic practice only."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.transfer.records import read, require, sha
from fiber.pro.model import initial, next_state
from fiber.pro.search import error
from fiber.tempo.features import axes, coordinates, encode, features
from fiber.tempo.model import Inverse, TimeModel
from fiber.tempo.timing import DIM, timing

from .practice import BATCH, GROUPS, ROOT, STEPS, TRAIN, check, fingerprint


def pool(folder=ROOT, device="cuda"):
    index = read(folder / "practice.json")
    require(
        len(index["entries"]) == GROUPS and index["settings"]["training_groups"] == TRAIN, "Split"
    )
    chunks = []
    for i, entry in enumerate(index["entries"]):
        with np.load(folder / f"group{i:03d}.npz", allow_pickle=False) as f:
            data = dict(f)
        check(data)
        require(
            entry["group"] == i
            and entry["train"] == (i < TRAIN)
            and fingerprint(data) == entry["digest"],
            "Practice set",
        )
        chunks.append(data)
    z, u, g, boxes = (
        torch.as_tensor(np.concatenate([a[k] for a in chunks]), device=device, dtype=torch.float32)
        for k in ("code", "action", "goal", "boxes")
    )
    x = initial(z)
    x[:, 1:] = next_state(x[:, :-1], z[:, 1:], u)
    x[:, 2:, 8:10] = u[:, :-1]
    d, a = error(z, g[:, None])
    ok = (d <= 8.25) & (a < 0.33)
    targets = F.pad(ok[:, 1:], (0, 15)).unfold(1, 16, 1).cummax(-1).values
    observed = (
        torch.arange(STEPS, device=device)[:, None] + torch.arange(16, device=device)
    ) < STEPS
    # Do not count unseen commands past the end of a practice recording as failures.
    available = (observed[None] | targets).float()
    return x, g, boxes, u, ~ok[:, :-1], targets.float(), available


def prepare(kind, folder=ROOT, device="cuda"):
    x, g, boxes, u, active, success, available = pool(folder, device)
    shape = x.shape
    n = TRAIN * BATCH
    j = torch.arange(shape[0], device=device)[:, None]
    step = torch.arange(STEPS, device=device)[None]
    train = active & (j < n)
    valid = active & (j >= n)
    if kind == "time":
        z = encode(x[:, :-1], g[:, None], boxes[:, None])
        data = (z, success, available)
    elif kind == "timed":
        # Compress the successful prefix into a conditional density. Requests
        # past 14 steps still supervise all 14 executed actions. Reached poses
        # add examples at shorter deadlines without relabeling unseen futures.
        d, a = error(x[:, 1:], g[:, None])
        time_grid = torch.arange(1, STEPS + 1, device=device)
        arrivals = (d <= 8.25) & (a < 0.33)
        entered = arrivals[:, None, :] & (time_grid > step[..., None])
        t = torch.where(entered, time_grid, STEPS + 1).amin(-1)
        pseudo = (t > STEPS) | (torch.rand(active.shape, device=device) < 0.18)
        chosen = (step + torch.randint(4, 18, size=active.shape, device=device)).clamp_max(STEPS)
        end = torch.where(pseudo, chosen, t)
        goal = torch.where(pseudo[..., None], x[j, end, :6], g[:, None])
        when = (end - step).float()
        z = torch.cat([encode(x[:, :-1], goal, boxes[:, None]), timing(x[:, :-1], goal, when)], -1)
        idx = step[:, :, None] + torch.arange(14, device=device)
        mask = idx < end[..., None]
        target = coordinates(F.pad(u, (0, 0, 0, 13))[:, idx[0]], *axes(x[:, :-1], goal))
        d, a = error(x[:, :-1], goal)
        good = ((d > 8.25) | (a >= 0.33)) & (~pseudo | (when >= 4))
        train &= good
        valid &= good
        data = (z, (target * mask[..., None]).flatten(-2))
    else:
        # A positive target comes from reaching the image goal or an achieved
        # pose along the observed path. No test task labels or poses are used.
        horizon = torch.randint(5, 15, size=active.shape, device=device)
        end = (step + horizon).clamp_max(STEPS)
        actual = x[j, end, :6]
        pseudo = (torch.rand(active.shape, device=device) < 0.35) | (~success[..., 13].bool())
        goal = torch.where(pseudo[..., None], actual, g[:, None])
        z = encode(x[:, :-1], goal, boxes[:, None])
        idx = step[:, :, None] + torch.arange(14, device=device)
        mask = idx < torch.where(pseudo, end, STEPS)[..., None]
        y = F.pad(u, (0, 0, 0, 13))[:, idx[0]]
        target = coordinates(y, *axes(x[:, :-1], goal))
        d, a = error(x[:, :-1], goal)
        relevant = ((d > 8.25) | (a >= 0.33)) & (~pseudo | ((end - step) >= 4))
        train &= relevant
        valid &= relevant
        data = (z, (target * mask[..., None]).flatten(-2))
    require(all(torch.isfinite(t).all() for t in data), "Nonfinite practice")
    return tuple(t[train] for t in data), tuple(t[valid] for t in data)


def loss(net, kind, data):
    if kind == "time":
        x, truth, valid = data
        logits = net(x)
        ce = (F.binary_cross_entropy_with_logits(logits, truth, reduction="none") * valid).sum()
        return ce / valid.sum().clamp_min(1.0)
    x, u = data
    noise = torch.randn_like(u)
    t = torch.rand_like(u[..., :1])
    z = torch.lerp(noise, u, t)
    velocity = net(x, z, t)
    return (velocity - u + noise).square().mean()


def fit(kind, seed=0, steps=14000, batch=2048, device="cuda", out=Path("models"), shards=None):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"tempo_{kind}_{seed}.pt"
    require(not path.exists(), str(path))
    started = time.monotonic()
    if shards is None:
        train, valid = prepare(kind, device=device)
        hashes = sha(ROOT / "practice.json")
    else:
        require(len(shards) == len(set(shards)), "Repeated shard")
        folders = [ROOT.parent / k for k in shards]
        chunks = [prepare(kind, folder=f, device=device) for f in folders]
        train, valid = [
            tuple(torch.cat(fields, 0) for fields in zip(*parts, strict=True))
            for parts in zip(*chunks, strict=True)
        ]
        hashes = {f.name: sha(f / "practice.json") for f in folders}
        del chunks
    perm = torch.randperm(len(valid[0]), device=device)[:8192]
    valid = tuple(t[perm] for t in valid)
    cfg = dict(features=features() + (DIM if kind == "timed" else 0))
    net = (TimeModel if kind == "time" else Inverse)(**cfg).to(device)
    teacher = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    ema = list(teacher.parameters())
    lr = 0.0017 if kind == "time" else 0.0013
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.014, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, steps, pct_start=0.07, cycle_momentum=False
    )
    print(
        "train", kind, seed, len(train[0]), "parameters", sum(p.numel() for p in params), flush=True
    )

    def grad():
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(len(train[0]), (batch,), device=device)
        value = loss(net, kind, [t[idx] for t in train])
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        return value.detach()

    cap = None
    total = torch.zeros((), device=device)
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
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.012, 1.0 / (i + 1)))
            total += value
            n += 1
            if i % 1000 == 0 or i + 1 == steps:
                # Preserve training random numbers across evaluation.
                with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                    torch.manual_seed(172)
                    val = loss(teacher, kind, valid)
                record = dict(
                    step=i,
                    train=float(total / n),
                    validation=float(val),
                    seconds=round(time.monotonic() - started, 3),
                )
                require(np.isfinite(record["train"] + record["validation"]), "Numerical divergence")
                log.append(record)
                print(record, flush=True)
                n = 0
                total.zero_()
    result = dict(
        model=teacher.state_dict(),
        kind=kind,
        config=cfg,
        seed=seed,
        log=log,
        step=steps - 1,
        steps=steps,
        batch=batch,
        lr=lr,
        data=hashes,
    )
    with path.open("xb") as f:
        torch.save(result, f)
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("time", "inverse", "timed"))
    parser.add_argument("--steps", type=int, default=14000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument(
        "--shards",
        nargs="+",
        choices=("practice", "round1", "edge", "round2", "sprint", "round3", "stretch"),
    )
    fit(**vars(parser.parse_args()))
