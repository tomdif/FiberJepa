"""Train event-conditioned proposals on the existing repeated visual practice."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha
from fiber.contour.controller import checkpoint_model
from fiber.pro.model import local
from fiber.tempo.features import axes, coordinates, encode

from .choice_data import CHUNK, arrival, index, joined
from .contact_fit import motions
from .knots import COUNT, DIM, GEOMETRY, MODES, OUT, warm
from .rally_fit import instructions
from .tournament import CHOICES, FILES, FOLDER, GROUPS, STEPS, TRAIN, H


def event_indices(x, entry):
    """First visible motion, half motion since then and terminal observation.

    Translation and angular travel are combined in image units. A label never
    goes past the observed entry or proposal horizon. A motionless interval
    puts all three events at its last frame.
    """
    size = x.shape[1] - 1
    t = torch.arange(CHOICES, device=x.device)
    tick = torch.arange(1, size + 1, device=x.device)
    end = torch.minimum(entry[:, None].clamp_max(size), t + H)
    # Rows that have already arrived will be dropped.
    end = torch.maximum(end, t + 1)
    inside = (tick > t[:, None]) & (tick <= end[..., None])
    changed = motions(x)
    event = inside & changed[:, None]
    onset = torch.where(event, tick, size + 1).amin(-1).minimum(end)
    delta = x[:, 1:, 2:6] - x[:, :-1, 2:6]
    dist = (delta[..., :2].square().sum(-1) + delta[..., 2:].square().sum(-1) * 24.5**2).sqrt()
    progress = (event * dist[:, None]).cumsum(-1)
    passed = event & (2 * progress >= progress[..., -1:])
    half = torch.where(passed, tick, size + 1).amin(-1).minimum(end)
    span = end - t
    clock = torch.stack([t + (span + 2) // 3, t + (2 * span + 2) // 3, end], -1)
    measured = torch.stack([onset, half, end], -1)
    return measured, clock


def labels(x, g, encoded, k):
    """Express landmark errors, turns and measured movement in the current goal frame."""
    t = torch.arange(CHOICES, device=x.device)
    now = x[:, :CHOICES]
    direction, flip = axes(now, g[:, None])
    y = x[torch.arange(len(x), device=x.device)[:, None, None], k]

    def vec(z):
        return local(z, direction[:, :, None]) * flip[:, :, None]

    phase = local(y[..., 4:6], now[:, :, None, 4:6]) * flip[:, :, None]
    remaining = vec(y[..., 2:4] - g[:, None, None, 2:4])
    future = encoded[torch.arange(len(x), device=x.device)[:, None, None], k]
    return torch.cat(
        [
            ((k - t[:, None]).float() / 7.0 - 1.0)[..., None],
            vec(y[..., :2] - y[..., 2:4]) / 30.0,
            remaining / 65.0,
            phase,
            vec(y[..., 6:8]),
            vec(y[..., 12:14]) / 10.0,
            y[..., 14:15] * flip[:, :, None, 1:] * 3.0,
            future,
        ],
        -1,
    )


def examples(net, x, g, b, u):
    entry, active = arrival(x, g)
    ticks = torch.arange(CHOICES, device=x.device)
    direction, flip = axes(x[:, :CHOICES], g[:, None])
    guide = torch.cat([instructions(entry, CHOICES), flip[..., 1:]], -1)
    scene = encode(x[:, :CHOICES], g[:, None], b[:, None])
    idx = ticks[:, None] + torch.arange(H, device=x.device)
    visible = (idx < STEPS) & (idx < entry[:, None, None])
    action = F.pad(u, (0, 0, 0, H))[:, idx]
    cmd = (coordinates(action, direction, flip) * visible[..., None]).flatten(-2)
    code = net.code(torch.cat([x, b[:, None].expand(-1, STEPS + 1, -1)], -1))
    a, v = event_indices(x, entry)
    targets = [labels(x, g, code, k).flatten(-2) for k in (a, v)]
    # Retain all attempts up to entry, including timeouts. Only the visible
    # commands and frames up to step 21 may contribute.
    row = torch.cat([scene, guide, cmd, *targets], -1)
    timing = (a - ticks[:, None])[active]
    info = torch.cat([torch.bincount(z, minlength=H + 1) for z in timing.unbind(-1)])
    return row[active], info


@torch.no_grad()
def collect(folder, groups, train, device):
    require(groups % CHUNK == train % CHUNK == 0 and groups > train >= CHUNK, "Split")
    receipt = index(folder, groups)
    net = checkpoint_model(Path("models") / FILES[0], device)
    split = []
    meta = dict(
        source=receipt,
        encoder=sha(Path("models") / FILES[0]),
        teacher=sha(Path("models") / FILES[1]),
        train=train,
        groups=groups,
    )
    for name, lo, hi in (("training", 0, train), ("validation", train, groups)):
        rows = []
        counts = []
        for j in range(lo, hi, CHUNK):
            x, g, b, u, _ = joined(folder, j, device)
            record, times = examples(net, x, g, b, u)
            rows.append(record)
            counts.append(times)
        data = torch.cat(rows)
        histogram = torch.stack(counts).sum(0).view(COUNT, H + 1)
        require(torch.isfinite(data).all() and (histogram.sum(1) == len(data)).all(), "Labels")
        meta[name] = dict(rows=len(data), offsets=histogram.tolist())
        split.append(data)
        del rows
    return *split, meta


def objective(net, tag, batch):
    scene, guide, target, a, b = torch.split(batch, [52, 3, H * 2, COUNT * DIM, COUNT * DIM], -1)
    reference = (a if MODES[tag][0] else b).unflatten(-1, (COUNT, DIM))
    noise = torch.randn_like(target)
    t = torch.rand_like(target[..., :1])
    z = torch.lerp(noise, target, t)
    condition = net.context(scene) + net.guide(guide)
    velocity, predicted = net.learn(condition, z, t)
    err = (velocity + noise - target).square().view(-1, H, 2).mean(-1)
    weight = 0.60 + 1.4 * torch.exp(-torch.arange(H, device=z.device, dtype=z.dtype) / 4.0)
    aux = F.smooth_l1_loss(predicted, reference, beta=0.35, reduction="none")
    geom = aux[..., :GEOMETRY].mean() + 0.65 * aux[..., 0].mean()
    code = aux[..., GEOMETRY:].mean()
    ticks = (predicted[..., 0] - reference[..., 0]).abs().mean() * 7.0
    return torch.stack([(weight * err).mean(), geom, code, err[:, 0].mean(), ticks])


def fit_one(tag, seed, data, valid, metadata, out, steps, batch, device):
    _, geometric, latent = MODES[tag]
    begin = time.monotonic()
    torch.manual_seed(seed)
    net = warm(device).train()
    target = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    average = list(target.parameters())
    maximum = 0.00030
    opt = torch.optim.AdamW(params, lr=maximum, weight_decay=0.01, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, maximum, steps, pct_start=0.10, cycle_momentum=False
    )
    path = out / f"{tag}_{seed}.pt"
    require(not path.exists(), str(path))
    valid = valid[:: max(1, len(valid) // 8192)].contiguous()
    print(tag, sum(p.numel() for p in params), tuple(data.shape), len(valid), flush=True)

    def gradient():
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(data), (batch,), device=device)
        vals = objective(net, tag, data[idx])
        (vals[0] + geometric * vals[1] + latent * vals[2]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.4)
        return vals.detach()

    cap = None
    total = torch.zeros(5, device=device)
    history = []
    count = 0
    for j in range(1, steps + 1):
        if j == 9 and device == "cuda":
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                metrics = gradient()
        if cap is None:
            metrics = gradient()
        else:
            cap.replay()
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, params, max(0.01, 1.0 / j))
            total += metrics
            count += 1
            if j == 1 or j % 1000 == 0 or j == steps:
                elapsed = round(time.monotonic() - begin, 2)
                check = objective(target, tag, valid)
                require(torch.isfinite(total + check).all(), "Divergence")
                history.append(
                    dict(
                        step=j,
                        train=(total / count).tolist(),
                        validation=check.tolist(),
                        seconds=elapsed,
                    )
                )
                print(
                    tag, j, "validation", [round(v, 5) for v in check.tolist()], elapsed, flush=True
                )
                count = 0
                total.zero_()
    with path.open("xb") as f:
        torch.save(
            dict(
                tag=tag,
                seed=seed,
                step=j,
                steps=steps,
                model=target.state_dict(),
                metadata=metadata,
                history=history,
                batch=batch,
                max_lr=maximum,
                mode=list(MODES[tag]),
            ),
            f,
        )
    print(path, sha(path), flush=True)


def fit(tags, out=OUT, folder=FOLDER, preview=0, seed=0, device="cuda", steps=12000, batch=1536):
    require(steps >= 20 and batch > 0, "Training schedule")
    require(not preview or (out != OUT and preview >= 4), "Separate preview")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out.mkdir(exist_ok=True, parents=True)
    groups, train = (preview, preview - CHUNK) if preview else (GROUPS, TRAIN)
    dataset = collect(folder, groups, train, device)
    for tag in tags:
        fit_one(tag, seed, *dataset, out, steps, batch, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(MODES))
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--preview", type=int, default=0)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--steps", type=int, default=12000)
    cli.add_argument("--batch", type=int, default=1536)
    fit(**vars(cli.parse_args()))
