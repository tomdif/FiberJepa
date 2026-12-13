"""Learn the action field from repeated approaches and their observed future codes."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha
from fiber.contour.controller import checkpoint_model
from fiber.tempo.features import axes, coordinates, encode

from .choice_data import CHUNK, arrival, index, joined
from .rally import DIMS, OFFSETS, OUT, desire, warm
from .tournament import FILES, FOLDER, GROUPS, REPEATS, STEPS, TRAIN, H

TICKS = STEPS + 1 - max(OFFSETS)
# Loss coefficient for predicting contact embeddings, use relative speed information.
MODES = {"rally": (0.35, True), "action": (0.0, True), "pooled": (0.35, False)}


def instructions(first, ticks):
    """Build training-only preferences from attempts on the same starting image."""
    a = first.view(-1, REPEATS)
    fast = (a == a.amin(1, keepdim=True)) & (a <= STEPS)
    # Signed tags distinguish a fast route on a difficult task from a
    # merely adequate route on an easy one.
    timely = a <= 16
    which = torch.stack([fast, timely], -1).flatten(0, 1).float() * 2.0 - 1.0
    return which[:, None].expand(-1, ticks, 2)


def examples(net, x, g, b, u):
    entry, active = arrival(x, g)
    prompt = instructions(entry, TICKS)
    tags = desire(x[:, :TICKS], g[:, None])
    guide = torch.cat((prompt, tags[..., 2:]), -1)
    scene = encode(x[:, :TICKS], g[:, None], b[:, None])
    tick = torch.arange(TICKS, device=x.device)
    idx = tick[:, None] + torch.arange(H, device=x.device)
    mask = (idx < STEPS) & (idx < (entry[:, None, None] + 1))
    moves = F.pad(u, (0, 0, 0, H))[:, idx]
    local = coordinates(moves, *axes(x[:, :TICKS], g[:, None]))
    local = (mask[..., None] * local).flatten(2)
    y = torch.cat([x, b[:, None].expand(-1, STEPS + 1, -1)], -1)
    z = net.code(y)
    code = torch.cat([z[:, k : k + TICKS] for k in OFFSETS], -1)
    data = torch.cat([scene, guide, local, code], -1)
    return data[active[:, :TICKS]], entry


@torch.no_grad()
def collect(folder, groups, train, device):
    receipt = index(folder, groups)
    net = checkpoint_model(Path("models") / FILES[0], device)
    labels, data = [], []
    for j in range(0, groups, CHUNK):
        x, g, b, u, _ = joined(folder, j, device)
        examples_j, entry = examples(net, x, g, b, u)
        data.append(examples_j)
        labels.append(entry)
    learning = torch.cat(data[: train // CHUNK])
    valid = torch.cat(data[train // CHUNK :])
    require(torch.isfinite(learning).all() and torch.isfinite(valid).all(), "Corrupt data")
    hdr = dict(
        source=receipt,
        teacher=sha(Path("models") / FILES[1]),
        train=train,
        groups=groups,
        times=list(OFFSETS),
        training_rows=len(learning),
        validation_rows=len(valid),
        training_counts=torch.bincount(torch.cat(labels[: train // CHUNK])).tolist(),
        validation_counts=torch.bincount(torch.cat(labels[train // CHUNK :])).tolist(),
    )
    return learning, valid, hdr


def unpack(batch):
    return torch.split(batch, (52, 3, H * 2, DIMS), -1)


def objective(net, tag, batch):
    x, guide, target, code = unpack(batch)
    if not MODES[tag][1]:
        guide = torch.cat((torch.zeros_like(guide[..., :2]), guide[..., 2:]), -1)
    noise = torch.randn_like(target)
    t = torch.rand_like(target[..., :1])
    z = torch.lerp(noise, target, t)
    field = net.context(x) + net.guide(guide)
    velocity, predicted = net.learn(field, z, t)
    # Early commands matter most under feedback. Give the rest of the path
    # enough weight to guide search through and beyond first contact.
    w = torch.arange(H, device=x.device, dtype=x.dtype)
    weight = 0.60 + 1.4 * (-w / 4.0).exp()
    action = (velocity + noise - target).square().view(-1, H, 2).mean(-1)
    motion = F.smooth_l1_loss(predicted, code, beta=0.45)
    return torch.stack(((weight * action).mean(), motion, action[:, 0].mean()))


def fit_one(tag, seed, data, valid, metadata, out, steps, batch, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    net = warm(device).train()
    teacher = copy.deepcopy(net).eval().requires_grad_(False)
    train = list(net.parameters())
    average = list(teacher.parameters())
    maximum = 0.00032
    opt = torch.optim.AdamW(train, lr=maximum, weight_decay=0.01, fused=device == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, maximum, steps, pct_start=0.1, cycle_momentum=False
    )
    checkpoint = out / f"{tag}_{seed}.pt"
    require(not checkpoint.exists(), str(checkpoint))
    valid = valid[:: max(1, len(valid) // 4096)].contiguous()
    print(tag, sum(p.numel() for p in train), tuple(data.shape), flush=True)

    def gradient():
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(len(data), (batch,), device=device)
        metrics = objective(net, tag, data[ids])
        (metrics[0] + MODES[tag][0] * metrics[1]).backward()
        torch.nn.utils.clip_grad_norm_(train, 1.4)
        return metrics.detach()

    cap = None
    total = torch.zeros(3, device=device)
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
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, train, max(0.01, 1.0 / j))
            total.add_(metrics)
            count += 1
            if j == 1 or j % 1000 == 0 or j == steps:
                elapsed = round(time.monotonic() - start, 2)
                check = objective(teacher, tag, valid)
                require(torch.isfinite(check + total).all(), "Nonfinite objective")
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
    with checkpoint.open("xb") as f:
        torch.save(
            dict(
                tag=tag,
                seed=seed,
                step=j,
                steps=steps,
                model=teacher.state_dict(),
                metadata=metadata,
                history=history,
                batch=batch,
                max_lr=maximum,
                coefficient=MODES[tag][0],
                tags=MODES[tag][1],
            ),
            f,
        )
    print(checkpoint, sha(checkpoint), flush=True)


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
