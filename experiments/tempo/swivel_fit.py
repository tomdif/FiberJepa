"""Learn the residual of a full push without accessing physical object state."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha
from fiber.contour.controller import checkpoint_model
from fiber.pro.model import local

from .choice_data import CHUNK, index, joined
from .swivel import OUT, TAGS, Correction, Swivel
from .tournament import BATCH, FILES, FOLDER, GROUPS, STEPS, TRAIN

SCANS = (0, 4, 8, 12)
HORIZONS = (1, 3, 6, 9)


def collect(folder, groups, train, device):
    digest = index(folder, groups)
    all_states, all_actions = [], []
    for j in range(0, groups, CHUNK):
        x, _, boxes, u, _ = joined(folder, j, device)
        z = torch.cat((x, boxes[:, None].expand(-1, STEPS + 1, -1)), -1)
        all_states.append(z)
        all_actions.append(u)
    states = torch.cat(all_states)
    actions = torch.cat(all_actions)
    n = train * BATCH
    validation = (states[n:], actions[n:])
    # The training sampler oversamples observed motion and turns without
    # using the device's true contact flags or completion labels.
    y = states[:n, 1:]
    active = (y[..., 12:14].norm(dim=-1) > 0.6) | (y[..., 14].abs() > 0.025)
    turn = y[..., 14].abs() > 0.10
    pools = {}
    options = {}
    for h in (1, 3, 5):
        # All supplied targets lie within each recorded sequence.
        span = STEPS - h + 1
        moving = active.unfold(-1, h, 1).any(-1)
        turns = turn.unfold(-1, h, 1).any(-1)
        choices = tuple(torch.where(mask) for mask in (moving, turns))
        require(all(len(q[0]) > 0 for q in choices), "Not enough observed motion")
        pools[h] = (n, span, choices)
        options[str(h)] = [n * span, *[len(a[0]) for a in choices]]
    meta = dict(
        source=digest,
        teacher=sha(Path("models") / FILES[0]),
        groups=groups,
        train=train,
        counts=options,
    )
    return states[:n], actions[:n], pools, validation, meta


def window(states, actions, pool, h, batch):
    n, span, choices = pool
    device = states.device
    size = batch // 4
    row = [torch.randint(n, (size,), device=device)]
    col = [torch.randint(span, (size,), device=device)]
    for (r, t), count in zip(choices, (batch - 2 * size, size), strict=True):
        indices = torch.randint(len(r), (count,), device=device)
        row.append(r[indices])
        col.append(t[indices])
    rows = torch.cat(row)[:, None]
    times = torch.cat(col)[:, None] + torch.arange(h + 1, device=device)
    return states[rows, times], actions[rows, times[:, :-1]]


def objective(model, frames, commands, match):
    y = frames[:, 0]
    states, codes = [], []
    for a in commands.unbind(1):
        y, z = model.step(y, a)
        states.append(y)
        codes.append(z)
    pred = torch.stack(states, 1)
    target = frames[:, 1:]
    e = pred[..., :6] - target[..., :6]

    def norm(x):
        return (x.square().sum(-1) + 0.08**2).sqrt()

    decay = torch.arange(1, commands.shape[1] + 1, device=y.device).float().rsqrt()
    p = norm(e[..., :2])
    b = norm(e[..., 2:4])
    a = norm(e[..., 4:6] * 20.0)

    # Same measured relative contact feature in both parameterizations.
    def rel(x):
        return local(x[..., :2] - x[..., 2:4], x[..., 4:6])

    near = ((60.0 - rel(target).norm(dim=-1)) / 22.0).clamp(0, 1)
    gap = norm(rel(target) - rel(pred))
    pose = (decay * (0.65 * p + b + 1.27 * a + 0.28 * near * gap)).mean()
    expected = model.base.code(target).detach()
    code = F.smooth_l1_loss(torch.stack(codes, 1), expected, beta=0.15)
    geometry = F.smooth_l1_loss(model.base.code(pred), expected, beta=0.15)
    total = pose + (0.60 * code + 0.35 * geometry if match else 0.0)
    return total, torch.stack([pose, code, geometry, p.mean(), b.mean(), a.mean()]).detach()


@torch.no_grad()
def evaluate(model, valid):
    states, actions = valid
    all_err, all_move = [], []
    for j in SCANS:
        targets = states[:, j + 1 : j + 10]
        y = model.rollout(states[:, j], actions[:, j : j + 9])
        finger = (targets[..., :2] - y[..., :2]).norm(dim=-1)
        position = (targets[..., 2:4] - y[..., 2:4]).norm(dim=-1)
        direction = local(targets[..., 4:6], y[..., 4:6])
        angle = torch.atan2(direction[..., 1], direction[..., 0]).abs() * (180 / math.pi)
        code = (model.base.code(targets) - model.base.code(y)).abs().mean(-1)
        moved = (targets[..., 12:14].norm(dim=-1) > 0.6) | (targets[..., 14].abs() > 0.025)
        all_move.append(moved.float().cumsum(1) > 0)
        all_err.append(torch.stack((finger, position, angle, code), -1))
    err = torch.cat(all_err)
    move = torch.cat(all_move)
    require(torch.isfinite(err).all(), "Invalid forecast")

    def summarize(x):
        return dict(n=len(x), mean=x.mean(0).tolist(), median=x.median(0).values.tolist())

    return {
        str(h): dict(all=summarize(err[:, h - 1]), motion=summarize(err[move[:, h - 1], h - 1]))
        for h in HORIZONS
    }


def fit_one(tag, base, dataset, baseline, device, out, steps, batch, seed):
    states, actions, pools, valid, metadata = dataset
    checkpoint = out / f"{tag}_{seed}.pt"
    require(not checkpoint.exists(), str(checkpoint))
    start = time.monotonic()
    torch.manual_seed(seed)
    pivot, match = TAGS[tag]
    layer = Correction().train().to(device)
    current = Swivel(base, layer, pivot=pivot)
    target = copy.deepcopy(layer).eval().requires_grad_(False)
    teacher = Swivel(base, target, pivot=pivot)
    params = list(layer.parameters())
    smooth = list(target.parameters())
    rate = 0.001
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.012, fused=device == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, rate, steps, pct_start=0.12, cycle_momentum=False
    )

    def gradient(h):
        opt.zero_grad(set_to_none=True)
        frames, u = window(states, actions, pools[h], h, batch)
        value, stats = objective(current, frames, u, match)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.1)
        return stats

    begin = last = count = 0
    total = torch.zeros(6, device=device)
    history = []
    print(tag, "parameters", sum(p.numel() for p in params), flush=True)
    for i in range(steps):
        h = (1, 3, 5)[3 * i // steps]
        if h != last:
            begin, last, graph = i, h, None
        if device == "cuda" and i == begin + 8:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats = gradient(h)
        if graph is None:
            stats = gradient(h)
        else:
            graph.replay()
        opt.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(smooth, params, max(0.01, 1 / (i + 1)))
            total.add_(stats)
            count += 1
            if (i + 1) % 500 == 0 or i + 1 == steps or (i + 1) % (steps // 3) == 0:
                elapsed = round(time.monotonic() - start, 2)
                require(torch.isfinite(total).all(), "Divergence")
                record = dict(
                    step=i + 1, horizon=h, train=(total / count).tolist(), seconds=elapsed
                )
                if (i + 1) % (steps // 3) == 0 or i + 1 == steps:
                    measurement = evaluate(teacher, valid)
                    record["validation"] = measurement
                    print(
                        tag,
                        "motion",
                        [[round(q, 4) for q in r["motion"]["mean"]] for r in measurement.values()],
                        flush=True,
                    )
                history.append(record)
                print(tag, i + 1, h, [round(q, 4) for q in record["train"]], elapsed, flush=True)
                count = 0
                total.zero_()
    with checkpoint.open("xb") as f:
        torch.save(
            dict(
                tag=tag,
                seed=seed,
                step=steps - 1,
                steps=steps,
                model=target.state_dict(),
                history=history,
                base=baseline,
                metadata=metadata,
                match=match,
                pivot=pivot,
                batch=batch,
                lr=rate,
            ),
            f,
        )
    print(checkpoint, sha(checkpoint), flush=True)


def train(tags, device="cuda", folder=FOLDER, out=OUT, steps=9000, batch=1536, seed=0, preview=0):
    require(steps >= 36 and steps % 3 == 0 and batch >= 4, "Schedule")
    require(not preview or (out != OUT and preview >= 4), "Separate preview")
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    groups, train = (preview, preview - CHUNK) if preview else (GROUPS, TRAIN)
    base = checkpoint_model(Path("models") / FILES[0], device)
    dataset = collect(folder, groups, train, device)
    print(dataset[-1], flush=True)
    baseline = evaluate(Swivel(base, Correction().to(device)), dataset[3])
    print(
        "Uncorrected",
        [[round(q, 4) for q in r["motion"]["mean"]] for r in baseline.values()],
        flush=True,
    )
    for tag in tags:
        fit_one(tag, base, dataset, baseline, device, out, steps, batch, seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(TAGS))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--steps", type=int, default=9000)
    cli.add_argument("--batch", type=int, default=1536)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--preview", type=int, default=0)
    train(**vars(cli.parse_args()))
